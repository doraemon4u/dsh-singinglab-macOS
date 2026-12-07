/**
 * 宿主平台与计算加速适配层（深度模块）：
 * 把操作系统、芯片/显卡探测、uv 安装包选择、PyTorch 源与版本校验、Python 子进程环境变量收口在这里，
 * 让 Setup / Studio / Agent 不再散落 process.platform 或 CUDA 硬编码。
 */

import { join } from 'node:path';

export const TSINGHUA_PYPI = 'https://pypi.tuna.tsinghua.edu.cn/simple';
export const PY_MIRROR = 'https://registry.npmmirror.com/-/binary/python-build-standalone';
export const TORCH_VERSION = '2.11.0';

export type AcceleratorBackend = 'cuda' | 'mps' | 'cpu';

export interface Accelerator {
  backend: AcceleratorBackend;
  name: string;
  /** CUDA 为显存（MB），Apple Silicon MPS 为统一内存（MB） */
  memoryMB: number;
  driver?: string;
  unifiedMemory?: boolean;
}

export interface TorchInstallSpec {
  version: string;
  flavor: string;
  label: string;
  /** 判断已安装的 torch.__version__ 是否已满足目标规格 */
  matchesInstalled(installedVersion: string): boolean;
  /** 按优先级尝试的 uv pip install 源参数 */
  indexCandidates: string[][];
}

export interface CheckInfo {
  torch: string;
  backend?: AcceleratorBackend;
  cuda?: boolean;
  mps?: boolean;
  device?: string | null;
}

export type PlatformId = 'win32-x64' | 'linux-x64' | 'linux-arm64' | 'darwin-arm64' | 'darwin-x64';

export type CommandRunner = (cmd: string, args: string[], env: NodeJS.ProcessEnv) => Promise<string>;

export interface HostPlatform {
  readonly id: PlatformId;
  readonly os: NodeJS.Platform;
  readonly arch: string;
  readonly supported: boolean;
  readonly unsupportedReason?: string;
  readonly hardwareStepName: string;
  readonly torchStepName: string;
  readonly envNeedName: string;
  readonly envBytesEstimate: number;
  readonly isWindows: boolean;

  pythonPath(engineRoot: string): string;
  uvPath(engineRoot: string): string;
  ffmpegPath(engineRoot: string): string;
  uvBinaryPattern(): RegExp;
  selectUvWheel(indexHtml: string, baseUrl: string): { url: string; version: string };
  detectAccelerator(): Promise<Accelerator | null>;
  describeAccelerator(acc: Accelerator | null): string;
  torchSpec(acc: Accelerator | null): TorchInstallSpec;
  /** 托管模式运行 Python 子进程时的环境变量（确保在 import torch 前生效） */
  runtimeEnv(engineRoot: string, baseEnv: NodeJS.ProcessEnv): NodeJS.ProcessEnv;
  /** 手动模式运行 Python 子进程时的环境变量 */
  manualEnv(baseEnv: NodeJS.ProcessEnv): NodeJS.ProcessEnv;
  describeCheck(info: CheckInfo): string;
}

/** nvidia-smi 不一定在 PATH 里：WSL 在 /usr/lib/wsl/lib，Windows 在 System32 */
const NVIDIA_SMI = [
  'nvidia-smi',
  '/usr/lib/wsl/lib/nvidia-smi',
  'C:\\Windows\\System32\\nvidia-smi.exe',
  'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe',
];

function classifyPlatform(os: NodeJS.Platform, arch: string): PlatformId {
  if (os === 'win32') return 'win32-x64';
  if (os === 'darwin') return arch === 'arm64' ? 'darwin-arm64' : 'darwin-x64';
  return arch === 'arm64' ? 'linux-arm64' : 'linux-x64';
}

function wheelTagPattern(id: PlatformId): { pattern: RegExp; label: string } {
  switch (id) {
    case 'win32-x64':
      return { pattern: /win_amd64\.whl$/, label: 'win_amd64' };
    case 'darwin-arm64':
      return { pattern: /macosx_\d+_\d+_arm64\.whl$/, label: 'macosx_arm64' };
    case 'darwin-x64':
      return { pattern: /macosx_\d+_\d+_x86_64\.whl$/, label: 'macosx_x86_64' };
    case 'linux-arm64':
      return { pattern: /manylinux_2_17_aarch64.*\.whl$/, label: 'manylinux_2_17_aarch64' };
    case 'linux-x64':
      return { pattern: /manylinux_2_17_x86_64.*\.whl$/, label: 'manylinux_2_17_x86_64' };
  }
}

async function detectNvidia(exec: CommandRunner, env: NodeJS.ProcessEnv): Promise<Accelerator | null> {
  for (const smi of NVIDIA_SMI) {
    try {
      const out = await exec(smi, ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'], env);
      const rows = out.trim().split(/\r?\n/).map((l) => l.split(',').map((x) => x.trim()));
      const pick = Number(env.CUDA_VISIBLE_DEVICES?.split(',')[0]);
      const row = rows[Number.isInteger(pick) && rows[pick] ? pick : 0];
      if (!row) continue;
      const [name, mem, driver] = row;
      if (name) return { backend: 'cuda', name, memoryMB: Number(mem) || 0, driver };
    } catch {
      /* 换下一个位置 */
    }
  }
  return null;
}

const MAC_SYSCTL = ['/usr/sbin/sysctl', 'sysctl'];

async function runSysctl(exec: CommandRunner, key: string, env: NodeJS.ProcessEnv): Promise<string | null> {
  for (const bin of MAC_SYSCTL) {
    try {
      const out = (await exec(bin, ['-n', key], env)).trim();
      if (out) return out;
    } catch {
      /* 换下一个路径 */
    }
  }
  return null;
}

async function detectAppleSilicon(exec: CommandRunner, env: NodeJS.ProcessEnv): Promise<Accelerator | null> {
  try {
    const [brandRaw, memRaw] = await Promise.all([
      runSysctl(exec, 'machdep.cpu.brand_string', env),
      runSysctl(exec, 'hw.memsize', env),
    ]);
    const name = brandRaw || 'Apple Silicon';
    const bytes = Number(memRaw ?? '0') || 0;
    const memoryMB = bytes > 0 ? Math.round(bytes / (1024 * 1024)) : 0;
    return { backend: 'mps', name, memoryMB, unifiedMemory: true };
  } catch {
    return { backend: 'mps', name: 'Apple Silicon', memoryMB: 0, unifiedMemory: true };
  }
}

export interface ResolveHostPlatformOptions {
  os?: NodeJS.Platform;
  arch?: string;
  exec: CommandRunner;
  env?: NodeJS.ProcessEnv;
}

export function resolveHostPlatform(opts: ResolveHostPlatformOptions): HostPlatform {
  const os = opts.os ?? process.platform;
  const arch = opts.arch ?? process.arch;
  const env = opts.env ?? process.env;
  const exec = opts.exec;
  const id = classifyPlatform(os, arch);
  const isWindows = os === 'win32';
  const isMacArm64 = id === 'darwin-arm64';
  const isMacX64 = id === 'darwin-x64';
  const { pattern: wheelPat, label: wheelLabel } = wheelTagPattern(id);

  return {
    id,
    os,
    arch,
    supported: !isMacX64,
    ...(isMacX64
      ? { unsupportedReason: '本机一键安装目前仅支持 Apple Silicon（M 系列芯片）的 macOS；Intel Mac 可使用播放器、歌库、手动模式或 SSH 远程学歌。' }
      : {}),
    hardwareStepName: isMacArm64 ? '检查 Apple 芯片' : '看看显卡',
    torchStepName: isMacArm64 ? '安装 PyTorch（MPS，约 0.3 GB）' : '安装 PyTorch（约 3 GB）',
    envNeedName: isMacArm64 ? '学歌环境（Python + PyTorch MPS，约 2 GB）' : '学歌环境（Python + PyTorch，约 5 GB）',
    envBytesEstimate: isMacArm64 ? 2e9 : 5e9,
    isWindows,

    pythonPath: (root) => (isWindows ? join(root, 'venv', 'Scripts', 'python.exe') : join(root, 'venv', 'bin', 'python')),
    uvPath: (root) => join(root, isWindows ? 'uv.exe' : 'uv'),
    ffmpegPath: (root) => join(root, 'bin', isWindows ? 'ffmpeg.exe' : 'ffmpeg'),
    uvBinaryPattern: () => (isWindows ? /\/scripts\/uv\.exe$/ : /\/scripts\/uv$/),

    selectUvWheel(indexHtml: string, baseUrl: string) {
      const links = [...indexHtml.matchAll(/href="([^"]+\/(uv-([\d.]+)-py3-none-[^"#]*?\.whl))(#[^"]*)?"/g)]
        .filter((m) => wheelPat.test(m[2]));
      const last = links.at(-1);
      if (!last) throw new Error(`清华源上找不到 uv 的安装包（${wheelLabel}）`);
      return { url: new URL(last[1], baseUrl).href, version: last[3] };
    },

    async detectAccelerator() {
      if (isMacArm64) return detectAppleSilicon(exec, env);
      if (isMacX64) return null;
      return detectNvidia(exec, env);
    },

    describeAccelerator(acc) {
      if (!acc) return '没找到可用显卡：能学，但会非常慢（只用 CPU）';
      const gb = Math.round(acc.memoryMB / 1024);
      if (acc.backend === 'mps') {
        const memText = gb > 0 ? `统一内存 ${gb} GB` : '统一内存';
        const hint = acc.memoryMB > 0 && acc.memoryMB <= 10240 ? '；内存较小，建议优先用「快速」配方或 anvuew 拆主唱' : '';
        return `${acc.name}，${memText}（MPS 加速${hint}）`;
      }
      return `${acc.name}，显存 ${gb} GB${acc.driver ? `，驱动 ${acc.driver}` : ''}`;
    },

    torchSpec(acc) {
      if (isMacArm64) {
        return {
          version: TORCH_VERSION,
          flavor: 'mps',
          label: `PyTorch ${TORCH_VERSION}（MPS）`,
          matchesInstalled: (have) => have.startsWith(TORCH_VERSION),
          indexCandidates: [['--index-url', TSINGHUA_PYPI], []],
        };
      }
      const flavor = !acc || acc.backend !== 'cuda'
        ? 'cpu'
        : Number((acc.driver ?? '').split('.')[0]) >= 570
          ? 'cu128'
          : 'cu126';
      return {
        version: TORCH_VERSION,
        flavor,
        label: `PyTorch ${TORCH_VERSION}（${flavor}）`,
        matchesInstalled: (have) => have.startsWith(TORCH_VERSION) && have.includes(`+${flavor}`),
        indexCandidates: [
          ['--index-url', `https://download.pytorch.org/whl/${flavor}`],
          ['--index-url', TSINGHUA_PYPI, '--find-links', `https://mirrors.aliyun.com/pytorch-wheels/${flavor}/`],
        ],
      };
    },

    runtimeEnv(engineRoot, baseEnv) {
      const sep = isWindows ? ';' : ':';
      const common: NodeJS.ProcessEnv = {
        ...baseEnv,
        PYTHONUTF8: '1',
        PYTHONIOENCODING: 'utf-8',
        KMP_DUPLICATE_LIB_OK: 'TRUE',
        HF_HUB_OFFLINE: '1',
        PATH: `${join(engineRoot, 'bin')}${sep}${baseEnv.PATH ?? ''}`,
      };
      if (os === 'darwin') {
        // 必须在 Python 子进程 import torch 之前生效，MSST / RMVPE / Applio 全部受益；
        // 不在此设置 OMP_NUM_THREADS=1，避免拖慢 CPU 上的 faster-whisper（Applio 内部会自行设置）
        common.PYTORCH_ENABLE_MPS_FALLBACK = '1';
      }
      return common;
    },

    manualEnv(baseEnv) {
      const common: NodeJS.ProcessEnv = {
        ...baseEnv,
        PYTHONUTF8: '1',
        PYTHONIOENCODING: 'utf-8',
      };
      if (os === 'darwin') common.PYTORCH_ENABLE_MPS_FALLBACK = '1';
      return common;
    },

    describeCheck(info) {
      const backend = info.backend ?? (info.cuda ? 'cuda' : info.mps ? 'mps' : 'cpu');
      if (backend === 'cuda') return `能用显卡：${info.device ?? 'CUDA'}`;
      if (backend === 'mps') return `能用 Apple 芯片加速（MPS）：${info.device ?? 'Apple Silicon'}`;
      return '只能用 CPU（会很慢）';
    },
  };
}
