declare module '@deepseek-ai/dsh-tools' {
  export function defineTool<T = Record<string, unknown>>(spec: {
    name: string;
    description: string;
    parameters: Record<string, unknown>;
    output: unknown;
    execute: (args: T, exec?: { agent?: { id: string } }) => Promise<string> | string;
  }): unknown;
}
