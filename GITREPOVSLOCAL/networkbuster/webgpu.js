// WebGPU Integration for NetworkBuster
// Provides GPU-accelerated features for imaging and AI processing

class WebGPUManager {
  constructor() {
    this.device = null;
    this.adapter = null;
    this.context = null;
    this.canvas = null;
  }

  async initialize() {
    if (!navigator.gpu) {
      throw new Error('WebGPU not supported');
    }

    this.adapter = await navigator.gpu.requestAdapter();
    if (!this.adapter) {
      throw new Error('No appropriate GPUAdapter found');
    }

    this.device = await this.adapter.requestDevice();

    // Create canvas for WebGPU rendering
    this.canvas = document.createElement('canvas');
    this.canvas.width = 800;
    this.canvas.height = 600;
    this.canvas.style.display = 'none'; // Hidden by default
    document.body.appendChild(this.canvas);

    this.context = this.canvas.getContext('webgpu');
    this.context.configure({
      device: this.device,
      format: navigator.gpu.getPreferredCanvasFormat(),
      alphaMode: 'premultiplied',
    });

    console.log('WebGPU initialized successfully');
    return true;
  }

  async createComputePipeline(shaderCode) {
    const shaderModule = this.device.createShaderModule({
      code: shaderCode,
    });

    const computePipeline = this.device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: shaderModule,
        entryPoint: 'main',
      },
    });

    return computePipeline;
  }

  async createRenderPipeline(vertexShader, fragmentShader) {
    const vertexModule = this.device.createShaderModule({
      code: vertexShader,
    });

    const fragmentModule = this.device.createShaderModule({
      code: fragmentShader,
    });

    const pipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: vertexModule,
        entryPoint: 'main',
      },
      fragment: {
        module: fragmentModule,
        entryPoint: 'main',
        targets: [{
          format: navigator.gpu.getPreferredCanvasFormat(),
        }],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });

    return pipeline;
  }

  createBuffer(data, usage) {
    const buffer = this.device.createBuffer({
      size: data.byteLength,
      usage: usage,
      mappedAtCreation: true,
    });
    new data.constructor(buffer.getMappedRange()).set(data);
    buffer.unmap();
    return buffer;
  }

  async submitCommand(encoder) {
    const commandBuffer = encoder.finish();
    this.device.queue.submit([commandBuffer]);
  }
}

// WebGPU Shaders for AI processing
const computeShader = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= arrayLength(&data)) {
    return;
  }
  // Simple AI processing example - normalize data
  data[i] = data[i] / (abs(data[i]) + 1.0);
}
`;

// Export for use in main app
window.WebGPUManager = WebGPUManager;
window.computeShader = computeShader;