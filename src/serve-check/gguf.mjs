import { openSync, readSync, closeSync, statSync } from "node:fs";

export const GGUF_TYPE_BPP = {
  0: 4, 1: 2, 30: 2, 2: 0.56, 3: 0.63, 6: 0.65, 7: 0.7, 8: 1.05,
  10: 0.33, 11: 0.44, 12: 0.56, 13: 0.65, 14: 0.75, 15: 1.05,
  16: 0.31, 17: 0.33, 18: 0.39, 19: 0.2, 20: 0.5, 21: 0.44,
  22: 0.33, 23: 0.53, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 29: 0.22,
};

const METADATA_SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

function reader(buf, stringOverflow = "string beyond read cap") {
  let off = 0;
  return {
    get offset() { return off; },
    set offset(value) { off = value; },
    u64() {
      const v = Number(buf.readBigUInt64LE(off));
      off += 8;
      return v;
    },
    u32() {
      const v = buf.readUInt32LE(off);
      off += 4;
      return v;
    },
    raw(n) {
      const b = buf.subarray(off, off + n);
      off += n;
      return b;
    },
    str() {
      const n = this.u64();
      if (off + n > buf.length) throw new Error(stringOverflow);
      return this.raw(n).toString("utf8");
    },
    skipValue(type) {
      if (type === 8) {
        this.str();
        return;
      }
      if (type === 9) {
        const etype = this.u32();
        const len = this.u64();
        if (etype === 8) {
          for (let i = 0; i < len; i++) this.str();
          return;
        }
        const s = METADATA_SIZES[etype];
        if (s === undefined) throw new Error(`unsupported array etype ${etype}`);
        off += s * Number(len);
        return;
      }
      const s = METADATA_SIZES[type];
      if (s === undefined) throw new Error(`unsupported metadata type ${type}`);
      off += s;
    },
  };
}

export function readGgufArchitecture(filePath, { cap = 262144 } = {}) {
  const fd = openSync(filePath, "r");
  try {
    const st = statSync(filePath);
    const buf = Buffer.alloc(Math.min(cap, st.size || cap));
    readSync(fd, buf, 0, buf.length, 0);
    if (buf.subarray(0, 4).toString("latin1") !== "GGUF") {
      throw new Error("not a GGUF file (bad magic)");
    }
    const r = reader(buf, "general.architecture beyond read cap");
    r.offset = 4 + 4 + 8;
    const nKv = r.u64();
    for (let i = 0; i < nKv; i++) {
      const key = r.str();
      const type = r.u32();
      if (key === "general.architecture") {
        if (type !== 8) throw new Error("general.architecture is not a string");
        return r.str();
      }
      r.skipValue(type);
    }
    throw new Error("general.architecture not found in metadata");
  } finally {
    closeSync(fd);
  }
}

function tensorReader(buf, cap) {
  const r = reader(buf);
  const need = (n, what) => {
    if (r.offset + n > buf.length) throw new Error(`${what} beyond read cap (${(cap / 1e6).toFixed(0)}MB)`);
  };
  const str = () => {
    const n = r.u64();
    need(n, "string");
    const s = buf.subarray(r.offset, r.offset + n).toString("utf8");
    r.offset += n;
    return s;
  };
  const skipValue = (type) => {
    if (type === 8) {
      str();
      return;
    }
    if (type === 9) {
      const etype = r.u32();
      const len = r.u64();
      if (etype === 8) {
        for (let i = 0; i < len; i++) str();
        return;
      }
      const s = METADATA_SIZES[etype];
      if (s === undefined) throw new Error(`unsupported array etype ${etype}`);
      need(s * Number(len), "array value");
      r.offset += s * Number(len);
      return;
    }
    const s = METADATA_SIZES[type];
    if (s === undefined) throw new Error(`unsupported metadata type ${type}`);
    need(s, "scalar value");
    r.offset += s;
  };
  return { r, need, str, skipValue };
}

export function largestGgufTensors(filePath, { top = 5, cap = 64 * 1024 * 1024 } = {}) {
  const fd = openSync(filePath, "r");
  try {
    const st = statSync(filePath);
    const buf = Buffer.alloc(Math.min(cap, st.size || cap));
    readSync(fd, buf, 0, buf.length, 0);
    if (buf.subarray(0, 4).toString("latin1") !== "GGUF") {
      throw new Error("not a GGUF file (bad magic)");
    }
    const { r, need, str, skipValue } = tensorReader(buf, cap);
    r.offset = 4 + 4;
    const nTensors = r.u64();
    const nKv = r.u64();
    for (let i = 0; i < nKv; i++) {
      str();
      skipValue(r.u32());
    }
    const acc = [];
    for (let i = 0; i < nTensors; i++) {
      const name = str();
      const nDims = r.u32();
      need(nDims * 8, "tensor dims");
      let params = 1;
      for (let d = 0; d < nDims; d++) params *= r.u64();
      need(4, "tensor dtype");
      const dtype = r.u32();
      need(8, "tensor offset");
      r.offset += 8;
      const bpp = GGUF_TYPE_BPP[dtype] ?? 2;
      acc.push({ name, params, dtype, bytes: Math.round(params * bpp) });
    }
    acc.sort((a, b) => b.bytes - a.bytes);
    return acc.slice(0, top);
  } finally {
    closeSync(fd);
  }
}
