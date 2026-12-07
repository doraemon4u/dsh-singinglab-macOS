import { describe, expect, it } from 'vitest';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { resolveHostPlatform, TORCH_VERSION, TSINGHUA_PYPI, type CommandRunner } from './platform';
import { formatPrepareExitError, stepProgress } from './learner';
import { Setup } from './setup';
import { expandSources } from './shelf';

const noopExec: CommandRunner = async () => {
  throw new Error('unexpected command');
};

const SAMPLE_UV_INDEX = `
<a href="../../packages/uv-0.7.1-py3-none-win_amd64.whl#sha256=1">uv-0.7.1-py3-none-win_amd64.whl</a>
<a href="../../packages/uv-0.7.1-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl#sha256=2">uv-0.7.1-linux-x64</a>
<a href="../../packages/uv-0.7.1-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl#sha256=3">uv-0.7.1-linux-arm64</a>
<a href="../../packages/uv-0.7.1-py3-none-macosx_11_0_arm64.whl#sha256=4">uv-0.7.1-mac-arm64</a>
<a href="../../packages/uv-0.7.2-py3-none-macosx_12_0_arm64.whl#sha256=5">uv-0.7.2-mac-arm64</a>
<a href="../../packages/uv-0.7.2-py3-none-macosx_10_12_x86_64.whl#sha256=6">uv-0.7.2-mac-x64</a>
`;

describe('HostPlatform (macOS arm64)', () => {
  it('detects Apple Silicon M2 unified memory via sysctl and builds MPS torch spec', async () => {
    const exec: CommandRunner = async (cmd, args) => {
      if ((cmd === '/usr/sbin/sysctl' || cmd === 'sysctl') && args[1] === 'machdep.cpu.brand_string') return 'Apple M2\n';
      if ((cmd === '/usr/sbin/sysctl' || cmd === 'sysctl') && args[1] === 'hw.memsize') return `${8 * 1024 ** 3}\n`;
      throw new Error(`unexpected ${cmd} ${args.join(' ')}`);
    };
    const p = resolveHostPlatform({ os: 'darwin', arch: 'arm64', exec });

    expect(p.id).toBe('darwin-arm64');
    expect(p.supported).toBe(true);
    expect(p.pythonPath('/eng')).toBe(join('/eng', 'venv', 'bin', 'python'));
    expect(p.uvPath('/eng')).toBe(join('/eng', 'uv'));
    expect(p.ffmpegPath('/eng')).toBe(join('/eng', 'bin', 'ffmpeg'));

    const acc = await p.detectAccelerator();
    expect(acc).toEqual({ backend: 'mps', name: 'Apple M2', memoryMB: 8192, unifiedMemory: true });
    expect(p.describeAccelerator(acc)).toContain('Apple M2');
    expect(p.describeAccelerator(acc)).toContain('统一内存 8 GB');
    expect(p.describeAccelerator(acc)).toContain('快速');

    const torch = p.torchSpec(acc);
    expect(torch.flavor).toBe('mps');
    expect(torch.matchesInstalled(TORCH_VERSION)).toBe(true);
    expect(torch.matchesInstalled('2.9.0')).toBe(false);
    expect(torch.indexCandidates[0]).toEqual(['--index-url', TSINGHUA_PYPI]);
  });

  it('selects latest macosx_*_arm64 wheel regardless of macOS deployment version', () => {
    const p = resolveHostPlatform({ os: 'darwin', arch: 'arm64', exec: noopExec });
    const picked = p.selectUvWheel(SAMPLE_UV_INDEX, `${TSINGHUA_PYPI}/uv/`);
    expect(picked.version).toBe('0.7.2');
    expect(picked.url).toContain('macosx_12_0_arm64.whl');
  });

  it('injects PYTORCH_ENABLE_MPS_FALLBACK=1 without setting global OMP_NUM_THREADS=1', () => {
    const p = resolveHostPlatform({ os: 'darwin', arch: 'arm64', exec: noopExec });
    const rt = p.runtimeEnv('/data/engine', { PATH: '/usr/bin' });
    expect(rt.PYTORCH_ENABLE_MPS_FALLBACK).toBe('1');
    expect(rt.KMP_DUPLICATE_LIB_OK).toBe('TRUE');
    expect(rt.OMP_NUM_THREADS).toBeUndefined();
    expect(rt.PATH).toBe(`${join('/data/engine', 'bin')}:/usr/bin`);

    const manual = p.manualEnv({});
    expect(manual.PYTORCH_ENABLE_MPS_FALLBACK).toBe('1');
  });

  it('describes MPS self-check cleanly', () => {
    const p = resolveHostPlatform({ os: 'darwin', arch: 'arm64', exec: noopExec });
    expect(p.describeCheck({ torch: TORCH_VERSION, backend: 'mps', mps: true, device: 'Apple M2 (MPS)' }))
      .toBe('能用 Apple 芯片加速（MPS）：Apple M2 (MPS)');
  });
});

describe('HostPlatform (Intel Mac & Win/Linux regression)', () => {
  it('marks darwin-x64 unsupported and fails fast during Setup.install()', async () => {
    const p = resolveHostPlatform({ os: 'darwin', arch: 'x64', exec: noopExec });
    expect(p.id).toBe('darwin-x64');
    expect(p.supported).toBe(false);
    expect(p.unsupportedReason).toContain('Apple Silicon');

    const root = await mkdtemp(join(tmpdir(), 'singinglab-x64-'));
    try {
      const setup = new Setup(root, root, () => {}, p);
      await expect(setup.install()).rejects.toThrow(/Apple Silicon/);
      expect(setup.steps.find((s) => s.id === 'gpu')?.state).toBe('failed');
      expect(setup.steps.find((s) => s.id === 'uv')?.state).toBe('pending');
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('preserves Windows CUDA driver tiering and wheel selection', async () => {
    const exec: CommandRunner = async () => 'NVIDIA GeForce RTX 4090, 24564, 572.16\n';
    const p = resolveHostPlatform({ os: 'win32', arch: 'x64', exec });
    const acc = await p.detectAccelerator();
    expect(acc).toEqual({ backend: 'cuda', name: 'NVIDIA GeForce RTX 4090', memoryMB: 24564, driver: '572.16' });

    const torch = p.torchSpec(acc);
    expect(torch.flavor).toBe('cu128');
    expect(torch.matchesInstalled(`${TORCH_VERSION}+cu128`)).toBe(true);
    expect(torch.matchesInstalled(`${TORCH_VERSION}+cpu`)).toBe(false);
    expect(p.selectUvWheel(SAMPLE_UV_INDEX, `${TSINGHUA_PYPI}/uv/`).url).toContain('win_amd64.whl');
    expect(p.runtimeEnv('C:\\eng', { PATH: 'C:\\Windows' }).PYTORCH_ENABLE_MPS_FALLBACK).toBeUndefined();
  });

  it('preserves Linux CUDA legacy driver fallback to cu126 and arm64 wheel selection', async () => {
    const exec: CommandRunner = async () => 'NVIDIA RTX 3080, 10240, 550.54\n';
    const p = resolveHostPlatform({ os: 'linux', arch: 'arm64', exec });
    const acc = await p.detectAccelerator();
    const torch = p.torchSpec(acc);
    expect(torch.flavor).toBe('cu126');
    expect(p.selectUvWheel(SAMPLE_UV_INDEX, `${TSINGHUA_PYPI}/uv/`).url).toContain('manylinux_2_17_aarch64');
  });

  it('expands Hugging Face URLs with hf-mirror fallback while honoring explicit mirror first', () => {
    const raw = ['{mirror}/a.bin', 'https://huggingface.co/org/repo/resolve/main/a.bin'];
    expect(expandSources(raw, '')).toEqual([
      'https://hf-mirror.com/org/repo/resolve/main/a.bin',
      'https://huggingface.co/org/repo/resolve/main/a.bin',
    ]);
    expect(expandSources(raw, 'https://mirror.example/base/')).toEqual([
      'https://mirror.example/base/a.bin',
      'https://hf-mirror.com/org/repo/resolve/main/a.bin',
      'https://huggingface.co/org/repo/resolve/main/a.bin',
    ]);
  });

  it('computes smooth sub-step progress during separation', () => {
    const start = stepProgress({ step: 'separate', state: 'start' })!;
    const mid = stepProgress({ step: 'separate', state: 'progress', ratio: 0.5 })!;
    const done = stepProgress({ step: 'separate', state: 'done' })!;
    expect(mid.progress).toBeGreaterThan(start.progress);
    expect(mid.progress).toBeLessThan(done.progress);
    expect(mid.label).toBe('把人声和伴奏分开（50%）');
  });

  it('reports timeout clearly even when prepare.py exits 143 on SIGTERM', () => {
    expect(formatPrepareExitError({ code: 143, timedOut: true, reason: '', tail: '' })).toBe('学得太久，停了');
    expect(formatPrepareExitError({ code: 1, timedOut: false, reason: '不是唱歌', tail: 'ignored' })).toBe('不是唱歌');
    expect(formatPrepareExitError({ code: 1, timedOut: false, reason: '', tail: 'Traceback...' })).toBe('学歌程序出错（1）：Traceback...');
    expect(formatPrepareExitError({ code: 143, timedOut: false, reason: '', tail: '' })).toBe('学歌程序出错（143）');
  });
});
