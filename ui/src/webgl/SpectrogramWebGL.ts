import type { ColormapId, SpectrogramTile } from '../types/soniclet';

const COLORMAP_INDEX: Record<ColormapId, number> = {
  viridis: 0,
  magma: 1,
  inferno: 2,
  plasma: 3,
  ocean: 4,
  grayscale: 5,
  inverted_gray: 6,
};

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_tex;
uniform float u_minDb;
uniform float u_maxDb;
uniform float u_brightness;
uniform float u_contrast;
uniform int u_colormap;
uniform int u_logFreq;
uniform float u_fMin;
uniform float u_fMax;

vec3 viridis(float t) {
  const vec3 c0 = vec3(0.267, 0.005, 0.329);
  const vec3 c1 = vec3(0.282, 0.140, 0.457);
  const vec3 c2 = vec3(0.127, 0.566, 0.550);
  const vec3 c3 = vec3(0.993, 0.906, 0.144);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}

vec3 magma(float t) {
  const vec3 c0 = vec3(0.001, 0.000, 0.014);
  const vec3 c1 = vec3(0.316, 0.071, 0.485);
  const vec3 c2 = vec3(0.716, 0.215, 0.475);
  const vec3 c3 = vec3(0.987, 0.645, 0.440);
  const vec3 c4 = vec3(0.987, 0.991, 0.749);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 inferno(float t) {
  const vec3 c0 = vec3(0.001, 0.000, 0.014);
  const vec3 c1 = vec3(0.341, 0.062, 0.429);
  const vec3 c2 = vec3(0.735, 0.216, 0.330);
  const vec3 c3 = vec3(0.978, 0.557, 0.035);
  const vec3 c4 = vec3(0.988, 0.998, 0.645);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 plasma(float t) {
  const vec3 c0 = vec3(0.050, 0.030, 0.528);
  const vec3 c1 = vec3(0.494, 0.012, 0.658);
  const vec3 c2 = vec3(0.798, 0.280, 0.470);
  const vec3 c3 = vec3(0.973, 0.580, 0.254);
  const vec3 c4 = vec3(0.940, 0.975, 0.131);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 oceanMap(float t) {
  const vec3 c0 = vec3(0.025, 0.055, 0.105);
  const vec3 c1 = vec3(0.045, 0.210, 0.365);
  const vec3 c2 = vec3(0.085, 0.530, 0.690);
  const vec3 c3 = vec3(0.220, 0.780, 0.860);
  const vec3 c4 = vec3(0.910, 0.985, 1.000);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 applyColormap(float t, int id) {
  t = clamp(t, 0.0, 1.0);
  if (id == 0) return viridis(t);
  if (id == 1) return magma(t);
  if (id == 2) return inferno(t);
  if (id == 3) return plasma(t);
  if (id == 4) return oceanMap(t);
  if (id == 5) return vec3(t);
  return vec3(1.0 - t);
}

void main() {
  float y = v_uv.y;
  if (u_logFreq == 1) {
    float fLo = max(10.0, u_fMin);
    float fHi = max(fLo + 10.0, u_fMax);
    float f = fLo * pow(fHi / fLo, y);
    y = clamp((f - u_fMin) / max(1.0, u_fMax - u_fMin), 0.0, 1.0);
  }
  float db = texture(u_tex, vec2(v_uv.x, y)).r;
  float span = max(1.0, u_maxDb - u_minDb);
  float norm = (db - u_minDb) / span;
  norm = (norm - 0.5) * u_contrast + 0.5 + u_brightness;
  vec3 rgb = applyColormap(norm, u_colormap);
  outColor = vec4(rgb, 1.0);
}
`;

export function sampleColormapRgb(t: number, cmap: ColormapId): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const lerp = (a: number[], b: number[], u: number): [number, number, number] => [
    Math.round((a[0] + (b[0] - a[0]) * u) * 255),
    Math.round((a[1] + (b[1] - a[1]) * u) * 255),
    Math.round((a[2] + (b[2] - a[2]) * u) * 255),
  ];
  const stops: Record<ColormapId, number[][]> = {
    viridis: [
      [0.267, 0.005, 0.329],
      [0.282, 0.14, 0.457],
      [0.127, 0.566, 0.55],
      [0.993, 0.906, 0.144],
    ],
    magma: [
      [0.001, 0.0, 0.014],
      [0.316, 0.071, 0.485],
      [0.716, 0.215, 0.475],
      [0.987, 0.645, 0.44],
      [0.987, 0.991, 0.749],
    ],
    inferno: [
      [0.001, 0.0, 0.014],
      [0.341, 0.062, 0.429],
      [0.735, 0.216, 0.33],
      [0.978, 0.557, 0.035],
      [0.988, 0.998, 0.645],
    ],
    plasma: [
      [0.05, 0.03, 0.528],
      [0.494, 0.012, 0.658],
      [0.798, 0.28, 0.47],
      [0.973, 0.58, 0.254],
      [0.94, 0.975, 0.131],
    ],
    ocean: [
      [0.025, 0.055, 0.105],
      [0.045, 0.21, 0.365],
      [0.085, 0.53, 0.69],
      [0.22, 0.78, 0.86],
      [0.91, 0.985, 1.0],
    ],
    grayscale: [
      [0, 0, 0],
      [1, 1, 1],
    ],
    inverted_gray: [
      [1, 1, 1],
      [0, 0, 0],
    ],
  };
  const pal = stops[cmap];
  const scaled = x * (pal.length - 1);
  const idx = Math.min(pal.length - 2, Math.floor(scaled));
  return lerp(pal[idx], pal[idx + 1], scaled - idx);
}

export interface SpectrogramRenderUniforms {
  minDb: number;
  maxDb: number;
  brightness: number;
  contrast: number;
  colormap: ColormapId;
  logFreq: boolean;
}

export class SpectrogramWebGL {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private texture: WebGLTexture | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private tile: SpectrogramTile | null = null;
  private hasFloatLinear = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.initGL();
  }

  private initGL(): void {
    const gl = this.canvas.getContext('webgl2', {
      antialias: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) return;
    this.gl = gl;

    // MANDATORY GUARDRAIL 2: Check OES_texture_float_linear before using LINEAR on R32F
    const ext = gl.getExtension('OES_texture_float_linear');
    this.hasFloatLinear = Boolean(ext);

    const vs = this.compile(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return;
    }
    this.program = prog;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'a_pos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.vao = vao;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const filterMode = this.hasFloatLinear ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.texture = tex;
  }

  private compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  public uploadTile(tile: SpectrogramTile): void {
    this.tile = tile;
    if (!this.gl || !this.texture) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, tile.cols, tile.rows, 0, gl.RED, gl.FLOAT, tile.data);
  }

  public render(uniforms: SpectrogramRenderUniforms): void {
    if (!this.tile) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    if (this.gl && this.program && this.texture && this.vao) {
      const gl = this.gl;
      gl.viewport(0, 0, w, h);
      gl.useProgram(this.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.uniform1i(gl.getUniformLocation(this.program, 'u_tex'), 0);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_minDb'), uniforms.minDb);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_maxDb'), uniforms.maxDb);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_brightness'), uniforms.brightness);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_contrast'), uniforms.contrast);
      gl.uniform1i(gl.getUniformLocation(this.program, 'u_colormap'), COLORMAP_INDEX[uniforms.colormap]);
      gl.uniform1i(gl.getUniformLocation(this.program, 'u_logFreq'), uniforms.logFreq ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_fMin'), this.tile.fMin);
      gl.uniform1f(gl.getUniformLocation(this.program, 'u_fMax'), this.tile.fMax);
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      return;
    }

    // 2D Canvas graceful fallback if WebGL2 unavailable
    const ctx2d = this.canvas.getContext('2d');
    if (!ctx2d) return;
    const { cols, rows, data } = this.tile;
    const img = ctx2d.createImageData(cols, rows);
    const span = Math.max(1, uniforms.maxDb - uniforms.minDb);
    for (let r = 0; r < rows; r++) {
      const dstRow = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        let norm = (data[r * cols + c] - uniforms.minDb) / span;
        norm = (norm - 0.5) * uniforms.contrast + 0.5 + uniforms.brightness;
        const [R, G, B] = sampleColormapRgb(norm, uniforms.colormap);
        const off = (dstRow * cols + c) * 4;
        img.data[off] = R;
        img.data[off + 1] = G;
        img.data[off + 2] = B;
        img.data[off + 3] = 255;
      }
    }
    const tmp = document.createElement('canvas');
    tmp.width = cols;
    tmp.height = rows;
    tmp.getContext('2d')?.putImageData(img, 0, 0);
    ctx2d.imageSmoothingEnabled = true;
    ctx2d.drawImage(tmp, 0, 0, w, h);
  }

  public dispose(): void {
    if (!this.gl) return;
    if (this.texture) this.gl.deleteTexture(this.texture);
    if (this.program) this.gl.deleteProgram(this.program);
    if (this.vao) this.gl.deleteVertexArray(this.vao);
    this.gl = null;
  }
}

/** 1-Click 300-DPI Publication Figure Export (PNG or Vector SVG) */
export function exportPublicationFigure(
  sourceCanvas: HTMLCanvasElement,
  tile: SpectrogramTile,
  uniforms: SpectrogramRenderUniforms,
  title: string,
  format: 'png' | 'svg',
): void {
  const dataUrl = sourceCanvas.toDataURL('image/png');
  if (format === 'png') {
    const out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    const ctx = out.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 34px Inter, sans-serif';
    ctx.fillText(`Soniclet v1.0.0 — ${title}`, 140, 74);
    ctx.font = '22px JetBrains Mono, monospace';
    ctx.fillStyle = '#475569';
    ctx.fillText(
      `Time: ${tile.tStart.toFixed(2)}–${tile.tEnd.toFixed(2)} s | Freq: ${(tile.fMin / 1000).toFixed(2)}–${(tile.fMax / 1000).toFixed(2)} kHz | Range: ${uniforms.minDb.toFixed(0)}..${uniforms.maxDb.toFixed(0)} dB`,
      140,
      114,
    );
    ctx.drawImage(sourceCanvas, 140, 145, 2040, 1060);
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 2;
    ctx.strokeRect(140, 145, 2040, 1060);

    // Colorbar
    for (let y = 0; y < 1060; y++) {
      const t = 1 - y / 1059;
      const [r, g, b] = sampleColormapRgb(t, uniforms.colormap);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(2210, 145 + y, 36, 2);
    }
    ctx.strokeRect(2210, 145, 36, 1060);
    ctx.fillStyle = '#0F172A';
    ctx.font = '22px JetBrains Mono, monospace';
    ctx.fillText(`${uniforms.maxDb.toFixed(0)} dB`, 2258, 165);
    ctx.fillText(`${uniforms.minDb.toFixed(0)} dB`, 2258, 1205);

    const a = document.createElement('a');
    a.href = out.toDataURL('image/png');
    a.download = `soniclet_figure_300dpi_${Date.now()}.png`;
    a.click();
    return;
  }

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675">
  <rect width="1200" height="675" fill="#ffffff"/>
  <text x="72" y="38" font-family="Inter, sans-serif" font-size="17" font-weight="600" fill="#0f172a">Soniclet v1.0.0 — ${title.replace(/&/g, '&amp;')}</text>
  <text x="72" y="58" font-family="JetBrains Mono, monospace" font-size="11" fill="#475569">Time ${tile.tStart.toFixed(2)}–${tile.tEnd.toFixed(2)} s · Freq ${(tile.fMin / 1000).toFixed(2)}–${(tile.fMax / 1000).toFixed(2)} kHz · ${uniforms.minDb.toFixed(0)}..${uniforms.maxDb.toFixed(0)} dB</text>
  <image href="${dataUrl}" x="72" y="72" width="1020" height="530" preserveAspectRatio="none"/>
  <rect x="72" y="72" width="1020" height="530" fill="none" stroke="#0f172a" stroke-width="1.2"/>
  <text x="582" y="638" text-anchor="middle" font-family="Inter, sans-serif" font-size="13" fill="#0f172a">Time (s)</text>
  <text x="24" y="337" text-anchor="middle" transform="rotate(-90 24 337)" font-family="Inter, sans-serif" font-size="13" fill="#0f172a">Frequency (kHz)</text>
</svg>`;
  const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `soniclet_publication_figure_${Date.now()}.svg`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
