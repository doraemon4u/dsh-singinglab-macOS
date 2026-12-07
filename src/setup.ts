/**
 * 一键装学歌环境（插件自己管的独立环境，不碰用户电脑上别的 Python）：
 *   硬件  检查可用加速硬件（Win/Linux 查 nvidia-smi；macOS Apple Silicon 查芯片与统一内存）
 *   uv    从清华 PyPI 取对应平台 wheel，解出 uv 可执行文件
 *   Python  uv 装 Python 3.11（优先 npmmirror 镜像，失败自动回退官方源）
 *   环境  uv venv
 *   torch  按平台与硬件装 PyTorch（macOS arm64 走标准 PyPI MPS 版；Win/Linux 走 CUDA/CPU 源）
 *   依赖  engine/requirements.txt，清华 PyPI（失败自动回退官方 PyPI）
 *   引擎  把插件里的 engine/（Applio、MSST 的推理代码）拷到 <数据目录>/engine/code
 *   自检  导入一遍核心推理包、验证 CUDA / MPS 可用性
 * 每一步都记状态（页面和她都能看），失败了说哪一步、为什么，可以从失败那步重试。
 */

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { chmod, copyFile, cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { inflateRawSync } from 'node:zlib';
import { PY_MIRROR, TSINGHUA_PYPI, resolveHostPlatform, type Accelerator, type CheckInfo, type HostPlatform } from './platform';

export type StepState = 'pending' | 'running' | 'done' | 'failed' | 'skipped';
export interface SetupStep { id: string; name: string; state: StepState; detail?: string; sec?: number }

export type Gpu = Accelerator;

export class Setup {
  readonly platform: HostPlatform;
  steps: SetupStep[];
  running = false;
  gpu: Gpu | null = null;

  constructor(
    readonly root: string,
    private readonly engineSrc: string,
    private readonly onChange: () => void,
    platform?: HostPlatform,
  ) {
    this.platform = platform ?? resolveHostPlatform({ exec: run });
    this.steps = [
      { id: 'gpu', name: this.platform.hardwareStepName, state: 'pending' },
      { id: 'uv', name: '安装工具 uv', state: 'pending' },
      { id: 'python', name: '安装 Python 3.11', state: 'pending' },
      { id: 'venv', name: '建学歌专用环境', state: 'pending' },
      { id: 'torch', name: this.platform.torchStepName, state: 'pending' },
      { id: 'deps', name: '安装其余依赖', state: 'pending' },
      { id: 'code', name: '放好学歌引擎', state: 'pending' },
      { id: 'check', name: '自检', state: 'pending' },
    ];
  }

  get python(): string { return this.platform.pythonPath(this.root); }
  get codeDir(): string { return join(this.root, 'code'); }
  private get uv(): string { return this.platform.uvPath(this.root); }
  private get readyFile(): string { return join(this.root, 'ready.json'); }

  /** 装好了没有（自检通过过一次，且 Python 和引擎代码还在） */
  async ready(): Promise<{ ok: boolean; info?: CheckInfo & { at?: number } }> {
    try {
      const info = JSON.parse(await readFile(this.readyFile, 'utf8'));
      return { ok: existsSync(this.python) && existsSync(join(this.codeDir, 'applio')), info };
    } catch {
      return { ok: false };
    }
  }

  /** 将插件最新 engine/ 推理代码增量同步到数据目录（保留已安放的 rvc/models 权重） */
  async syncCode(): Promise<void> {
    if (!existsSync(this.codeDir)) return;
    await cp(this.engineSrc, this.codeDir, { recursive: true, force: true });
  }

  private mark(id: string, state: StepState, detail?: string, sec?: number) {
    const s = this.steps.find((x) => x.id === id)!;
    s.state = state;
    s.detail = detail;
    if (sec !== undefined) s.sec = sec;
    this.onChange();
  }

  /** 从头装（已经做好的步骤会很快过去）；同时只跑一次 */
  async install(): Promise<void> {
    if (this.running) return;
    this.running = true;
    for (const s of this.steps) { s.state = 'pending'; s.detail = undefined; s.sec = undefined; }
    this.onChange();
    try {
      await mkdir(this.root, { recursive: true });
      await this.step('gpu', async () => {
        if (!this.platform.supported) throw new Error(this.platform.unsupportedReason ?? '当前系统架构不支持本机一键安装');
        this.gpu = await this.platform.detectAccelerator();
        return this.platform.describeAccelerator(this.gpu);
      });
      await this.step('uv', () => this.installUv());
      const env = this.env();
      await this.step('python', async () => {
        try {
          await run(this.uv, ['python', 'install', '3.11'], env);
        } catch {
          // 镜像偶尔缺少新版本或 macOS 构建时，自动回退官方源
          const fallbackEnv = { ...env };
          delete fallbackEnv.UV_PYTHON_INSTALL_MIRROR;
          await run(this.uv, ['python', 'install', '3.11'], fallbackEnv);
        }
        return 'Python 3.11';
      });
      await this.step('venv', async () => {
        if (existsSync(this.python)) return '已经有了';
        await run(this.uv, ['venv', join(this.root, 'venv'), '--python', '3.11'], env);
        return '';
      });
      await this.step('torch', async () => {
        const spec = this.platform.torchSpec(this.gpu);
        const have = await run(this.python, ['-c', 'import torch; print(torch.__version__)'], env).then((o) => o.trim(), () => '');
        if (spec.matchesInstalled(have)) return `${spec.label}（已经有了）`;
        const pkgs = [`torch==${spec.version}`, `torchaudio==${spec.version}`];
        const base = [
          'pip', 'install', '--python', this.python, ...pkgs,
          ...(have ? ['--reinstall-package', 'torch', '--reinstall-package', 'torchaudio'] : []),
        ];
        let lastErr: unknown;
        for (const indexArgs of spec.indexCandidates) {
          try {
            await run(this.uv, [...base, ...indexArgs], env);
            lastErr = null;
            break;
          } catch (err) {
            lastErr = err;
          }
        }
        if (lastErr) throw lastErr;
        return spec.label;
      });
      await this.step('deps', async () => {
        const req = join(this.engineSrc, 'requirements.txt');
        try {
          await run(this.uv, ['pip', 'install', '--python', this.python, '-r', req, '--index-url', TSINGHUA_PYPI], env);
        } catch {
          await run(this.uv, ['pip', 'install', '--python', this.python, '-r', req], env);
        }
        // ffmpeg：用 imageio-ffmpeg 包里自带的那个，放到 engine/bin 下叫 ffmpeg，学歌时加进 PATH
        const ff = (await run(this.python, ['-c', 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'], env)).trim().split(/\r?\n/).pop()!.trim();
        await mkdir(join(this.root, 'bin'), { recursive: true });
        const ffTo = this.platform.ffmpegPath(this.root);
        await copyFile(ff, ffTo);
        if (!this.platform.isWindows) await chmod(ffTo, 0o755);
        // 下载缓存很大，装完就清掉
        await run(this.uv, ['cache', 'clean'], env).catch(() => '');
        return '';
      });
      await this.step('code', async () => {
        await rm(this.codeDir, { recursive: true, force: true });
        await cp(this.engineSrc, this.codeDir, { recursive: true });
        return '';
      });
      await this.step('check', async () => {
        const checkEnv = this.platform.runtimeEnv(this.root, env);
        const out = await run(this.python, ['-c', CHECK], checkEnv);
        const info = JSON.parse(out.trim().split('\n').pop()!) as CheckInfo;
        await writeFile(this.readyFile, JSON.stringify({ ...info, at: Date.now() }, null, 2));
        return this.platform.describeCheck(info);
      });
    } finally {
      this.running = false;
      this.onChange();
    }
  }

  private async step(id: string, body: () => Promise<string>): Promise<void> {
    const t = Date.now();
    this.mark(id, 'running');
    try {
      const detail = await body();
      this.mark(id, 'done', detail, Math.round((Date.now() - t) / 1000));
    } catch (err) {
      this.mark(id, 'failed', (err as Error).message.slice(-400), Math.round((Date.now() - t) / 1000));
      throw err;
    }
  }

  private env(): NodeJS.ProcessEnv {
    return {
      ...process.env,
      UV_PYTHON_INSTALL_MIRROR: PY_MIRROR,
      UV_PYTHON_INSTALL_DIR: join(this.root, 'python'),
      UV_CACHE_DIR: join(this.root, 'uv-cache'),
      UV_LINK_MODE: 'copy',
      UV_HTTP_TIMEOUT: '120',
      PYTHONUTF8: '1',
    };
  }

  /** uv 的安装包（wheel）就是个 zip，里面有 uv 可执行文件 */
  private async installUv(): Promise<string> {
    if (existsSync(this.uv)) return '已经有了';
    const baseUrl = `${TSINGHUA_PYPI}/uv/`;
    const index = await (await fetch(baseUrl, { signal: AbortSignal.timeout(30_000) })).text();
    const { url, version } = this.platform.selectUvWheel(index, baseUrl);
    const zip = Buffer.from(await (await fetch(url, { signal: AbortSignal.timeout(180_000) })).arrayBuffer());
    const bin = unzipOne(zip, (name) => this.platform.uvBinaryPattern().test(name));
    if (!bin) throw new Error('uv 安装包里没找到 uv');
    await writeFile(this.uv, bin, { mode: 0o755 });
    return `uv ${version}`;
  }
}

const CHECK = `
import json, platform, subprocess, torch, torchaudio, librosa, soundfile, faiss, faster_whisper, einops, rotary_embedding_torch, PoPE_pytorch, ml_collections, transformers, pedalboard, av
cuda_ok = torch.cuda.is_available()
mps_ok = False
if not cuda_ok and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    try:
        _ = torch.zeros(1, device="mps").item()
        mps_ok = True
    except Exception:
        mps_ok = False
if cuda_ok:
    backend, device = "cuda", torch.cuda.get_device_name(0)
elif mps_ok:
    brand = None
    for sc in ("/usr/sbin/sysctl", "sysctl"):
        try:
            brand = subprocess.check_output([sc, "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
            if brand:
                break
        except Exception:
            pass
    backend, device = "mps", f"{brand or platform.machine() or 'Apple Silicon'} (MPS)"
else:
    backend, device = "cpu", None
print(json.dumps({"torch": torch.__version__, "backend": backend, "cuda": cuda_ok, "mps": mps_ok, "device": device}))
`;

/** 跑一个命令，成功返回输出；失败带上最后几行 */
export function run(cmd: string, args: string[], env: NodeJS.ProcessEnv): Promise<string> {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '', err = '';
    child.stdout.setEncoding('utf8').on('data', (c: string) => { out = (out + c).slice(-20000); });
    child.stderr.setEncoding('utf8').on('data', (c: string) => { err = (err + c).slice(-4000); });
    child.on('error', reject);
    child.on('close', (code) => (code === 0 ? resolve(out) : reject(new Error(`${cmd.split(/[\\/]/).pop()} 失败（${code}）：${(err || out).trim().split('\n').slice(-6).join(' / ')}`))));
  });
}

/** 从 zip 里取一个文件（只支持 stored / deflate，够 wheel 用） */
export function unzipOne(zip: Buffer, match: (name: string) => boolean): Buffer | null {
  // 找中央目录结尾
  let eocd = -1;
  for (let i = zip.length - 22; i >= Math.max(0, zip.length - 65557); i--) {
    if (zip.readUInt32LE(i) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) return null;
  const count = zip.readUInt16LE(eocd + 10);
  let p = zip.readUInt32LE(eocd + 16);
  for (let n = 0; n < count; n++) {
    if (zip.readUInt32LE(p) !== 0x02014b50) return null;
    const method = zip.readUInt16LE(p + 10);
    const csize = zip.readUInt32LE(p + 20);
    const nameLen = zip.readUInt16LE(p + 28), extraLen = zip.readUInt16LE(p + 30), commentLen = zip.readUInt16LE(p + 32);
    const local = zip.readUInt32LE(p + 42);
    const name = zip.toString('utf8', p + 46, p + 46 + nameLen);
    if (match(name)) {
      const lNameLen = zip.readUInt16LE(local + 26), lExtraLen = zip.readUInt16LE(local + 28);
      const data = zip.subarray(local + 30 + lNameLen + lExtraLen, local + 30 + lNameLen + lExtraLen + csize);
      return method === 0 ? Buffer.from(data) : inflateRawSync(data);
    }
    p += 46 + nameLen + extraLen + commentLen;
  }
  return null;
}
