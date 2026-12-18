//! The card through wgpu: Vulkan, DirectX 12 or Metal. One of the two ways
//! gpu.rs has to a card; the other is cuda.rs.

use super::gpu::B;

/// Bytes of parameters one dispatch sees: eight 32-bit words.
const PARAMS: u64 = 32;
/// Dispatches queued before the queue is sent on its own.
const SLOTS: usize = 1024;

pub struct Op {
    name: &'static str,
    pipe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bindings: usize,
}

/// One dispatch waiting to go: its shader, its buffers, its parameters, its
/// grid of workgroups.
pub type Step<'g> = (&'g Op, wgpu::BindGroup, [u32; 8], (u32, u32));

pub struct Card {
    device: wgpu::Device,
    queue: wgpu::Queue,
    stride: u64,
    /// The largest buffer this card takes in one piece, in bytes.
    max_bytes: u64,
    params: wgpu::Buffer,
    profile: Option<Profile>,
}

/// What opening a card found out about it.
pub struct Opened {
    pub card: Card,
    pub name: String,
    /// Tensor cores reachable: 16 x 16 tiles, f16 operands, f32 sums.
    pub tensor: bool,
    /// Threads that hold one tensor-core tile between them.
    pub subgroup: u32,
}

/// GPU time per kernel, from a timestamp either side of every dispatch.
/// Asking for it makes every submission wait for its answer, so it is off
/// unless `--profile` is given.
struct Profile {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f64,
    /// Kernel name -> (dispatches, nanoseconds).
    totals: std::cell::RefCell<std::collections::BTreeMap<&'static str, (u64, f64)>>,
}

impl Card {
    /// Kernel name -> (dispatches, nanoseconds) since the last call. Empty
    /// unless profiling.
    pub fn profile(&self) -> std::collections::BTreeMap<&'static str, (u64, f64)> {
        self.profile.as_ref().map(|p| std::mem::take(&mut *p.totals.borrow_mut())).unwrap_or_default()
    }

    pub fn open(profile: bool, tensor: bool) -> Result<Opened, String> {
        // Vulkan first and alone: asking DX12 as well costs 0.45 s at every
        // start on Windows, only to list its adapters. The other backends
        // are tried where Vulkan has no GPU to offer.
        let adapter = [wgpu::Backends::VULKAN, wgpu::Backends::DX12 | wgpu::Backends::METAL]
            .into_iter()
            .find_map(|backends| {
                let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
                desc.backends = backends;
                // No memory_budget_thresholds: tried, and taken out. On the
                // NVIDIA driver the check is made against a 214 MiB upload
                // window, so one upload of 116 MiB was refused on a card with
                // 11 GiB free, while the card's own budget read 15 GiB with
                // 5 GiB held by other programs. vdvlt's plan is the guard.
                let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
                let adapter = pollster::block_on(wgpu::Instance::new(desc).request_adapter(&options)).ok()?;
                (adapter.get_info().device_type != wgpu::DeviceType::Cpu).then_some(adapter)
            })
            .ok_or("none found, or only a software one")?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let stride = (limits.min_uniform_buffer_offset_alignment as u64).max(PARAMS);
        let max_bytes = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
        let mut features = wgpu::Features::empty();
        let half = wgpu::Features::SHADER_F16 | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let tensor = tensor
            && adapter.features().contains(half)
            && adapter.cooperative_matrix_properties().iter().any(|c| {
                (c.m_size, c.n_size, c.k_size) == (16, 16, 16) && format!("{:?}->{:?}", c.ab_type, c.cr_type) == "F16->F32"
            });
        if tensor {
            features |= half;
        }
        if profile {
            if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                return Err("this GPU cannot time its own work (--profile)".into());
            }
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vdvlt"),
            required_features: features,
            required_limits: limits,
            // SAFETY: the tensor-core shaders use only the one mode checked
            // above, in uniform control flow, on tiles that are in range.
            experimental_features: if tensor { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| e.to_string())?;
        // A fault on the card ends this process with a line vdvlt can read:
        // "out of memory" is its cue to run the stage again one size down.
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
            match e {
                wgpu::Error::OutOfMemory { .. } => eprintln!("[vdvlt] engine: out of memory on the card"),
                other => eprintln!("[vdvlt] engine: the GPU refused a step: {other}"),
            }
            std::process::exit(1);
        }));
        device.set_device_lost_callback(|reason, why| {
            // Also called when the device is let go at the end of a run.
            if reason == wgpu::DeviceLostReason::Unknown {
                // A buffer the card has no room for is reported this way too.
                if why.to_ascii_lowercase().contains("memory") {
                    eprintln!("[vdvlt] engine: out of memory on the card");
                } else {
                    eprintln!("[vdvlt] engine: the GPU stopped answering (a driver reset, or the card was taken away): {why}");
                }
                std::process::exit(1);
            }
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SLOTS as u64 * stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let profile = profile.then(|| {
            let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: SLOTS as u64 * 16, usage, mapped_at_creation: false });
            Profile {
                set: device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 * SLOTS as u32 }),
                resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
                read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
                period: queue.get_timestamp_period() as f64,
                totals: Default::default(),
            }
        });
        // AMD runs 64 threads to a subgroup, NVIDIA and Intel 32 or fewer.
        let subgroup = if info.vendor == 0x1002 { 64 } else { 32 };
        let name = format!("{:?}: {}", info.backend, info.name);
        Ok(Opened { card: Card { device, queue, stride, max_bytes, params, profile }, name, tensor, subgroup })
    }

    /// A buffer larger than the card takes in one piece cannot be made at
    /// all. Said in the words of a full card, because the cure is the same:
    /// fewer photos, or a smaller working size.
    fn room(&self, bytes: u64) {
        if bytes > self.max_bytes {
            eprintln!(
                "[vdvlt] engine: out of memory: this many photos at this size need {} MiB in one piece, and this card takes {} MiB",
                bytes >> 20,
                self.max_bytes >> 20
            );
            std::process::exit(1);
        }
    }

    /// A buffer holding these bytes, a whole number of words of them.
    /// Through the queue's own staging rather than a buffer mapped at
    /// creation: measured 2.3 times quicker for the 356 MB of encoder weights.
    pub fn send(&self, bytes: &[u8]) -> wgpu::Buffer {
        self.room(bytes.len() as u64);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len().max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b, 0, bytes);
        b
    }

    /// A buffer with room for `n` numbers, zeroed.
    pub fn scratch(&self, n: usize) -> wgpu::Buffer {
        self.room(n as u64 * 4);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Compile a compute shader. `spec` lists its storage bindings from
    /// binding 1 on. The layout is written out, not inferred, so the
    /// parameter block can sit at a different offset for every dispatch.
    pub fn op(&self, name: &'static str, src: &str, spec: &[B]) -> Op {
        let buffer = |binding: u32, ty, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform, true)];
        for (i, &b) in spec.iter().enumerate() {
            entries.push(buffer(i as u32 + 1, wgpu::BufferBindingType::Storage { read_only: b == B::Ro }, false));
        }
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Op { name, pipe, layout, bindings: spec.len() }
    }

    /// Copy `n` numbers out. Returns once everything sent before it is done.
    pub fn read(&self, src: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let size = (n * 4) as u64;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, size);
        self.queue.submit([enc.finish()]);
        rb.map_async(wgpu::MapMode::Read, 0..size, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let v = rb.get_mapped_range(0..size).map(|m| bytemuck::cast_slice(&m).to_vec()).unwrap_or_default();
        rb.unmap();
        v
    }

    /// One dispatch of `op` over `bufs`, added to `steps`; the queue is sent
    /// on its own when it is full.
    pub fn step<'g>(&self, steps: &mut Vec<Step<'g>>, op: &'g Op, bufs: &[&wgpu::Buffer], params: [u32; 8], grid: (u32, u32)) {
        assert_eq!(bufs.len(), op.bindings, "wrong number of buffers for this shader");
        assert!(grid.0 <= 65535 && grid.1 <= 65535, "dispatch grid too large: {grid:?}");
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: std::num::NonZeroU64::new(PARAMS) }),
        }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &op.layout, entries: &entries });
        steps.push((op, bind, params, grid));
        if steps.len() == SLOTS {
            self.flush(steps);
        }
    }

    /// Send everything queued as one submission.
    pub fn flush(&self, steps: &mut Vec<Step>) {
        if steps.is_empty() {
            return;
        }
        let stride = self.stride as usize;
        let mut bytes = vec![0u8; steps.len() * stride];
        for (i, s) in steps.iter().enumerate() {
            bytes[i * stride..i * stride + PARAMS as usize].copy_from_slice(bytemuck::cast_slice(&s.2));
        }
        self.queue.write_buffer(&self.params, 0, &bytes);
        let mut enc = self.device.create_command_encoder(&Default::default());
        let prof = self.profile.as_ref();
        for (i, (op, bind, _, grid)) in steps.iter().enumerate() {
            let timestamp_writes = prof.map(|p| wgpu::ComputePassTimestampWrites {
                query_set: &p.set,
                beginning_of_pass_write_index: Some(2 * i as u32),
                end_of_pass_write_index: Some(2 * i as u32 + 1),
            });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
            pass.set_pipeline(&op.pipe);
            pass.set_bind_group(0, bind, &[(i * stride) as u32]);
            pass.dispatch_workgroups(grid.0, grid.1, 1);
        }
        let Some(p) = prof else {
            self.queue.submit([enc.finish()]);
            steps.clear();
            return;
        };
        let size = steps.len() as u64 * 16;
        enc.resolve_query_set(&p.set, 0..2 * steps.len() as u32, &p.resolve, 0);
        enc.copy_buffer_to_buffer(&p.resolve, 0, &p.read, 0, size);
        self.queue.submit([enc.finish()]);
        p.read.map_async(wgpu::MapMode::Read, 0..size, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(m) = p.read.get_mapped_range(0..size) {
            let ticks: &[u64] = bytemuck::cast_slice(&m);
            let mut totals = p.totals.borrow_mut();
            for (i, s) in steps.iter().enumerate() {
                let e = totals.entry(s.0.name).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * p.period;
            }
        }
        p.read.unmap();
        steps.clear();
    }
}
