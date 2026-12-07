// 宿主端 → lib/index.js（Node ESM）；网页端 → lib/client.js（DSH 的动态 client 模块，React 由网页外壳提供）
import { execFileSync } from 'node:child_process';
import { existsSync, realpathSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { build } from 'esbuild';
import { rm } from 'node:fs/promises';

/** 找到本机安装的 dsh 的 node_modules（含 @deepseek-ai/dsh-tools），让独立仓库也能打包 agent.ts */
function findDshNodeModules() {
  const dirs = [];
  if (process.env.DSH_NODE_MODULES && existsSync(process.env.DSH_NODE_MODULES)) {
    dirs.push(process.env.DSH_NODE_MODULES);
  }
  try {
    const cmd = process.platform === 'win32' ? 'where' : 'which';
    const bin = execFileSync(cmd, ['dsh'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
      .trim()
      .split(/\r?\n/)[0];
    if (bin) {
      let cur = dirname(realpathSync(bin));
      for (let i = 0; i < 6; i++) {
        const nm = join(cur, 'node_modules');
        if (existsSync(join(nm, '@deepseek-ai', 'dsh-tools'))) {
          dirs.push(nm);
          break;
        }
        cur = dirname(cur);
      }
    }
  } catch { /* 本机没装全局 dsh 时走默认解析 */ }
  return dirs;
}

await rm('lib', { recursive: true, force: true });
const nodePaths = findDshNodeModules();
// 插件本体和 AI 工具两个入口，共用的模块（runtime.ts）拆进 lib/chunks/，两边拿到的是同一份
await build({
  entryPoints: { index: 'src/index.ts', agent: 'src/agent.ts' },
  outdir: 'lib',
  chunkNames: 'chunks/[name]-[hash]',
  splitting: true,
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node22',
  nodePaths,
  sourcemap: true,
});
await build({
  entryPoints: ['src/client.tsx'],
  outfile: 'lib/client.js',
  bundle: true,
  platform: 'browser',
  format: 'cjs',
  target: 'es2022',
  jsx: 'automatic',
  external: ['react', 'react/jsx-runtime'],
  minify: true,
  banner: { js: 'window.__ModuleLoader__.load({id:"dsh-singinglab",factory:(require)=>{var module={exports:{}};var exports=module.exports;' },
  footer: { js: 'return module.exports;}});' },
  define: { 'process.env.NODE_ENV': '"production"' },
});
console.log('built lib/index.js and lib/client.js');
