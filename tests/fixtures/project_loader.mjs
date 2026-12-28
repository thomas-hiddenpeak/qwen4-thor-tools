// Only the test process imports this loader. Replace the HTTP adapter
// before the Chat client loads, while preserving the SDK and wire checks.
export function resolve(specifier, context, nextResolve) {
  if (specifier === './node_transport.mjs' &&
      context.parentURL?.endsWith('/tools/examples/js/chat_client.mjs')) {
    return { url: new URL('./project_transport.mjs', import.meta.url).href, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
