import type { ColormapId, SpectrogramTile } from '../types/soniclet';
import { sampleColormapRgb } from './SpectrogramWebGL';

export type Surface3DMode = 'solid' | 'wireframe' | 'waterfall';

const VERT_3D = `#version 300 es
in vec3 a_pos;
in vec3 a_normal;
in vec3 a_color;

uniform mat4 u_mvp;
out vec3 v_normal;
out vec3 v_color;

void main() {
  v_normal = a_normal;
  v_color = a_color;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}
`;

const FRAG_3D = `#version 300 es
precision highp float;
in vec3 v_normal;
in vec3 v_color;
uniform int u_unlit;
out vec4 outColor;

void main() {
  if (u_unlit == 1) {
    outColor = vec4(v_color, 1.0);
    return;
  }
  vec3 N = normalize(v_normal);
  vec3 L = normalize(vec3(0.45, 0.85, 0.55));
  vec3 V = normalize(vec3(0.0, 0.5, 1.0));
  vec3 H = normalize(L + V);
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.25;
  vec3 col = v_color * (0.34 + 0.66 * diff) + vec3(spec);
  outColor = vec4(col, 1.0);
}
`;

function mat4Multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4Perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

function mat4Translate(x: number, y: number, z: number): Float32Array {
  const m = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
  return m;
}

function mat4RotateX(rad: number): Float32Array {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
}

function mat4RotateY(rad: number): Float32Array {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

export class Surface3DWebGL {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private meshVao: WebGLVertexArrayObject | null = null;
  private meshVbo: WebGLBuffer | null = null;
  private cageVao: WebGLVertexArrayObject | null = null;
  private cageVbo: WebGLBuffer | null = null;
  private solidIdxBuf: WebGLBuffer | null = null;
  private wireIdxBuf: WebGLBuffer | null = null;
  private waterfallIdxBuf: WebGLBuffer | null = null;
  private solidCount = 0;
  private wireCount = 0;
  private waterfallCount = 0;
  private cageCount = 0;

  public yaw = -0.62;
  public pitch = 0.52;
  public distance = 3.15;
  public panX = 0;
  public panY = -0.05;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.initGL();
  }

  private initGL(): void {
    const gl = this.canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
    if (!gl) return;
    this.gl = gl;

    const vs = this.compile(gl, gl.VERTEX_SHADER, VERT_3D);
    const fs = this.compile(gl, gl.FRAGMENT_SHADER, FRAG_3D);
    if (!vs || !fs) return;
    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
    this.program = prog;

    // Build 3D axes cage (-1..1 X, 0..1 Y, -1..1 Z)
    const c = [0.42, 0.52, 0.65];
    const cageVerts: number[] = [];
    const pushLine = (x1: number, y1: number, z1: number, x2: number, y2: number, z2: number) => {
      cageVerts.push(x1, y1, z1, 0, 1, 0, c[0], c[1], c[2]);
      cageVerts.push(x2, y2, z2, 0, 1, 0, c[0], c[1], c[2]);
    };
    pushLine(-1, 0, -1, 1, 0, -1);
    pushLine(1, 0, -1, 1, 0, 1);
    pushLine(1, 0, 1, -1, 0, 1);
    pushLine(-1, 0, 1, -1, 0, -1);
    pushLine(-1, 0, -1, -1, 0.9, -1);
    pushLine(-1, 0.9, -1, 1, 0.9, -1);
    pushLine(-1, 0.9, -1, -1, 0.9, 1);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cageVerts), gl.STATIC_DRAW);
    this.bindAttribs(gl, prog);
    gl.bindVertexArray(null);
    this.cageVao = vao;
    this.cageVbo = vbo;
    this.cageCount = cageVerts.length / 9;
  }

  private bindAttribs(gl: WebGL2RenderingContext, prog: WebGLProgram): void {
    const stride = 9 * 4;
    const pLoc = gl.getAttribLocation(prog, 'a_pos');
    const nLoc = gl.getAttribLocation(prog, 'a_normal');
    const cLoc = gl.getAttribLocation(prog, 'a_color');
    gl.enableVertexAttribArray(pLoc);
    gl.vertexAttribPointer(pLoc, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(nLoc);
    gl.vertexAttribPointer(nLoc, 3, gl.FLOAT, false, stride, 3 * 4);
    gl.enableVertexAttribArray(cLoc);
    gl.vertexAttribPointer(cLoc, 3, gl.FLOAT, false, stride, 6 * 4);
  }

  private compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null;
  }

  public updateSurface(tile: SpectrogramTile, minDb: number, maxDb: number, colormap: ColormapId): void {
    if (!this.gl || !this.program) return;
    const gl = this.gl;

    const gx = Math.min(96, tile.cols);
    const gz = Math.min(64, tile.rows);
    const span = Math.max(1, maxDb - minDb);
    const heights = new Float32Array(gx * gz);

    for (let z = 0; z < gz; z++) {
      const r = Math.min(tile.rows - 1, Math.floor((z / Math.max(1, gz - 1)) * (tile.rows - 1)));
      for (let x = 0; x < gx; x++) {
        const c = Math.min(tile.cols - 1, Math.floor((x / Math.max(1, gx - 1)) * (tile.cols - 1)));
        const db = tile.data[r * tile.cols + c];
        const norm = Math.max(0, Math.min(1, (db - minDb) / span));
        heights[z * gx + x] = norm;
      }
    }

    const verts = new Float32Array(gx * gz * 9);
    for (let z = 0; z < gz; z++) {
      for (let x = 0; x < gx; x++) {
        const h = heights[z * gx + x];
        const hl = heights[z * gx + Math.max(0, x - 1)];
        const hr = heights[z * gx + Math.min(gx - 1, x + 1)];
        const hd = heights[Math.max(0, z - 1) * gx + x];
        const hu = heights[Math.min(gz - 1, z + 1) * gx + x];
        const nx = (hl - hr) * 2.2;
        const ny = 1.0;
        const nz = (hd - hu) * 2.2;
        const [R, G, B] = sampleColormapRgb(h, colormap);
        const idx = (z * gx + x) * 9;
        verts[idx] = (x / (gx - 1)) * 2 - 1;
        verts[idx + 1] = h * 0.85;
        verts[idx + 2] = (z / (gz - 1)) * 2 - 1;
        verts[idx + 3] = nx;
        verts[idx + 4] = ny;
        verts[idx + 5] = nz;
        verts[idx + 6] = R / 255;
        verts[idx + 7] = G / 255;
        verts[idx + 8] = B / 255;
      }
    }

    const solidIdx: number[] = [];
    const wireIdx: number[] = [];
    const waterfallIdx: number[] = [];
    for (let z = 0; z < gz - 1; z++) {
      for (let x = 0; x < gx - 1; x++) {
        const a = z * gx + x;
        const b = a + 1;
        const c = (z + 1) * gx + x;
        const d = c + 1;
        solidIdx.push(a, c, b, b, c, d);
        wireIdx.push(a, b, a, c);
      }
    }
    for (let x = 0; x < gx; x += 2) {
      for (let z = 0; z < gz - 1; z++) {
        waterfallIdx.push(z * gx + x, (z + 1) * gx + x);
      }
    }

    if (this.meshVao) gl.deleteVertexArray(this.meshVao);
    if (this.meshVbo) gl.deleteBuffer(this.meshVbo);
    if (this.solidIdxBuf) gl.deleteBuffer(this.solidIdxBuf);
    if (this.wireIdxBuf) gl.deleteBuffer(this.wireIdxBuf);
    if (this.waterfallIdxBuf) gl.deleteBuffer(this.waterfallIdxBuf);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    this.bindAttribs(gl, this.program);
    gl.bindVertexArray(null);
    this.meshVao = vao;
    this.meshVbo = vbo;

    this.solidIdxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.solidIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(solidIdx), gl.STATIC_DRAW);
    this.solidCount = solidIdx.length;

    this.wireIdxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.wireIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(wireIdx), gl.STATIC_DRAW);
    this.wireCount = wireIdx.length;

    this.waterfallIdxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.waterfallIdxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(waterfallIdx), gl.STATIC_DRAW);
    this.waterfallCount = waterfallIdx.length;
  }

  public render(mode: Surface3DMode, clearRgb: [number, number, number] = [0.03, 0.045, 0.068]): void {
    if (!this.gl || !this.program) return;
    const gl = this.gl;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(clearRgb[0], clearRgb[1], clearRgb[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const proj = mat4Perspective(Math.PI / 4, w / h, 0.1, 30.0);
    const trans = mat4Translate(this.panX, this.panY - 0.25, -this.distance);
    const rotX = mat4RotateX(this.pitch);
    const rotY = mat4RotateY(this.yaw);
    const mvp = mat4Multiply(proj, mat4Multiply(trans, mat4Multiply(rotX, rotY)));

    gl.useProgram(this.program);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.program, 'u_mvp'), false, mvp);

    // Draw 3D Axes Cage
    if (this.cageVao) {
      gl.uniform1i(gl.getUniformLocation(this.program, 'u_unlit'), 1);
      gl.bindVertexArray(this.cageVao);
      gl.drawArrays(gl.LINES, 0, this.cageCount);
    }

    // Draw Surface
    if (this.meshVao) {
      gl.bindVertexArray(this.meshVao);
      if (mode === 'solid' && this.solidIdxBuf) {
        gl.uniform1i(gl.getUniformLocation(this.program, 'u_unlit'), 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.solidIdxBuf);
        gl.drawElements(gl.TRIANGLES, this.solidCount, gl.UNSIGNED_INT, 0);
      } else if (mode === 'wireframe' && this.wireIdxBuf) {
        gl.uniform1i(gl.getUniformLocation(this.program, 'u_unlit'), 1);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.wireIdxBuf);
        gl.drawElements(gl.LINES, this.wireCount, gl.UNSIGNED_INT, 0);
      } else if (mode === 'waterfall' && this.waterfallIdxBuf) {
        gl.uniform1i(gl.getUniformLocation(this.program, 'u_unlit'), 1);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.waterfallIdxBuf);
        gl.drawElements(gl.LINES, this.waterfallCount, gl.UNSIGNED_INT, 0);
      }
      gl.bindVertexArray(null);
    }
  }

  public dispose(): void {
    if (!this.gl) return;
    if (this.meshVao) this.gl.deleteVertexArray(this.meshVao);
    if (this.meshVbo) this.gl.deleteBuffer(this.meshVbo);
    if (this.cageVao) this.gl.deleteVertexArray(this.cageVao);
    if (this.cageVbo) this.gl.deleteBuffer(this.cageVbo);
    if (this.solidIdxBuf) this.gl.deleteBuffer(this.solidIdxBuf);
    if (this.wireIdxBuf) this.gl.deleteBuffer(this.wireIdxBuf);
    if (this.waterfallIdxBuf) this.gl.deleteBuffer(this.waterfallIdxBuf);
    if (this.program) this.gl.deleteProgram(this.program);
    this.gl = null;
  }
}
