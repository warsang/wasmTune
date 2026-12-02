import { existsSync, createReadStream } from "node:fs";
import { rename } from "node:fs/promises";
import path from "node:path";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execAsync = promisify(execFile);

export async function hashAndRename(filePath, webDir) {
  const sha256 = await new Promise((resolve, reject) => {
    const h = crypto.createHash("sha256");
    const s = createReadStream(filePath);
    s.on("data", (d) => h.update(d));
    s.on("end", () => resolve(h.digest("hex")));
    s.on("error", reject);
  });
  const { size } = await import("node:fs/promises").then((m) => m.stat(filePath));
  const short = sha256.slice(0, 8);
  const dir = path.dirname(filePath);
  const ext = path.extname(filePath);
  const stem = path.basename(filePath, ext);
  const hashed = path.join(dir, `${stem}.${short}${ext}`);
  if (hashed !== filePath) await rename(filePath, hashed);
  return { url: "/" + path.relative(webDir, hashed).split(path.sep).join("/"), sha256, bytes: size, short };
}

export async function which(cmd) {
  try {
    const { stdout } = await execAsync(process.platform === "win32" ? "where" : "which", [cmd]);
    return stdout.trim().split("\n")[0] ?? null;
  } catch {
    return null;
  }
}

export async function pythonHasMlc() {
  for (const py of ["python3", "python"]) {
    try {
      await execAsync(py, ["-m", "mlc_llm", "--help"]);
      return "python-mlc";
    } catch {
      continue;
    }
  }
  return null;
}

export { execAsync, existsSync };
