export const TEMPLATE = `
<style>
  :host { display: block; font-family: system-ui, sans-serif; }
  .wrap { border: 1px solid #333; border-radius: 12px; overflow: hidden; max-width: 420px; }
  .head { padding: 10px 12px; background: #111; color: #eee; font-size: 13px; display: flex; justify-content: space-between; }
  .log { height: 300px; overflow-y: auto; padding: 10px; background: #0b0b0b; color: #e8e8e8; font-size: 13px; }
  .row { margin: 6px 0; } .u { color: #9ecbff; } .a { color: #d7f0d7; }
  .form { display: flex; border-top: 1px solid #333; }
  input { flex: 1; padding: 10px; border: 0; background: #141414; color: #eee; }
  button { padding: 0 14px; border: 0; background: #2b6cb0; color: white; cursor: pointer; }
  .status { font-size: 11px; color: #888; padding: 6px 10px; background: #111; }
  .pending .dots::after { content: ""; animation: sc-dots 1.4s steps(4, end) infinite; }
  @keyframes sc-dots { 0% { content: ""; } 25% { content: "."; } 50% { content: ".."; } 75% { content: "..."; } }
  .pending .hint { color: #777; font-size: 11px; }
</style>
<div class="wrap">
  <div class="head"><span class="title">Site assistant</span><span class="engine">…</span></div>
  <div class="log" part="log"></div>
  <div class="status">loading model…</div>
  <form class="form"><input placeholder="Ask about this site…" /><button>Send</button></form>
</div>`;
