import type { EpisodeFile } from "./viewer";

export type End = "quit" | "limit" | "manual" | "change" | "hidden";
type Rows = Pick<EpisodeFile, "commands" | "assist" | "hashes">;
export type Header = Omit<EpisodeFile, keyof Rows> & {
  meta: {
    session_id: string;
    source: "human";
    auto: boolean;
    client_build: string;
    opponent: { policy: string; knobs: Record<string, number>; model_id: string | null };
    map_profile: string;
    input_device: "mouse" | "gamepad" | "mixed";
    outcome: { kills: number; deaths: number; duration_s: number; ended: End };
  };
};
interface Entry {
  id: string;
  header: Header;
  bytes: number;
  ticks: number;
  input: boolean;
  final: boolean;
}
export function eligible(e: Pick<Entry, "ticks" | "input" | "header">) {
  return e.ticks > 0 && (!e.header.meta.auto || (e.ticks >= 1200 && e.input));
}

let database: Promise<IDBDatabase> | undefined;
export function openCache() {
  return database ??= new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open("fps-recordings", 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore("sessions", { keyPath: "id" });
      req.result.createObjectStore("chunks");
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
function complete(tx: IDBTransaction) {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error ?? new Error("Local quota reached"));
  });
}
export async function entries(): Promise<Entry[]> {
  const tx = (await openCache()).transaction("sessions");
  const r = tx.objectStore("sessions").getAll();
  await complete(tx);
  return r.result;
}
const range = (id: string) => IDBKeyRange.bound([id, 0], [id, Infinity]);
export async function clearLocal(list: Entry[]) {
  const tx = (await openCache()).transaction(["sessions", "chunks"], "readwrite");
  for (const e of list) {
    const sessions = tx.objectStore("sessions");
    const r = sessions.get(e.id);
    r.onsuccess = () => {
      if (r.result?.ticks !== e.ticks) return;
      sessions.delete(e.id);
      tx.objectStore("chunks").delete(range(e.id));
    };
  }
  await complete(tx);
}

const fields = ["commands", "assist", "hashes"] as const;
type Chunk = Record<typeof fields[number], Blob>;
export function assemble(header: Header, chunks: Chunk[]) {
  const parts: BlobPart[] = [JSON.stringify(header).slice(0, -1)];
  for (const key of fields) {
    parts.push(',"' + key + '":[');
    chunks.forEach((chunk, i) => parts.push(i ? "," : "", chunk[key]));
    parts.push("]");
  }
  return new Blob([...parts, "}"], { type: "application/json" });
}
async function readChunks(e: Entry): Promise<Chunk[]> {
  const tx = (await openCache()).transaction("chunks");
  const r = tx.objectStore("chunks").getAll(IDBKeyRange.bound([e.id, 0], [e.id, e.ticks], false, true));
  await complete(tx);
  if (!r.result.length) throw new Error("Session already removed");
  return r.result;
}
async function replay(e: Entry) {
  return assemble(e.header, await readChunks(e));
}
export function download(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
export async function archive(e: Entry) {
  const response = await fetch("/__recordings", { method: "POST", body: await replay(e) });
  if (!response.ok || !(await response.json()).path) throw new Error("Save failed. Retry or export local recordings.");
  await clearLocal([e]);
}

export class Capture {
  header: Header;
  ticks = 0;
  input = false;
  failed = false;
  private warned = false;
  private bytes = 0;
  private rows: Rows = { commands: [], assist: [], hashes: [] };
  private pending = Promise.resolve();

  constructor(header: Header) { this.header = header; }

  step(commands: Float32Array, assist: Float32Array, hash: string, pad: boolean) {
    const device = pad ? "gamepad" : "mouse";
    const meta = this.header.meta;
    if (commands.subarray(0, 10).some(Boolean)) {
      meta.input_device = this.input && meta.input_device !== device ? "mixed" : device;
      this.input = true;
    }
    this.rows.commands.push(Array.from(commands));
    this.rows.assist.push(Array.from(assist));
    this.rows.hashes.push(hash);
    this.ticks++;
  }

  checkpoint(ended: End, final: boolean) {
    const header = structuredClone(this.header);
    Object.assign(header.meta.outcome, { duration_s: this.ticks / 60, ended });
    const rows = this.rows;
    this.rows = { commands: [], assist: [], hashes: [] };
    const start = this.ticks - rows.hashes.length;
    const chunk = {} as Chunk;
    for (const key of fields) {
      chunk[key] = new Blob([JSON.stringify(rows[key]).slice(1, -1)]);
      this.bytes += chunk[key].size;
    }
    const bytes = this.bytes + new Blob([JSON.stringify(header)]).size + 64;
    const id = header.meta.session_id;
    const e = { id, header, bytes, ticks: this.ticks, input: this.input, final };
    return { e, chunk, start };
  }

  flush(ended: End, final: boolean, quotaMB: number, dev: boolean, notify: (s: string) => void) {
    if (!this.ticks || this.failed) return this.pending;
    const { e, chunk, start } = this.checkpoint(ended, final);
    const { id, header, bytes } = e;
    this.pending = this.pending.then(async () => {
      if (this.failed) return;
      if (final && !eligible(e)) return clearLocal([{ ...e, ticks: start }]);
      // Commit a contiguous prefix and its exact outcome in one transaction.
      const tx = (await openCache()).transaction(["sessions", "chunks"], "readwrite");
      const sessions = tx.objectStore("sessions");
      const all = sessions.getAll();
      all.onsuccess = () => {
        const list: Entry[] = all.result;
        if ((list.find(x => x.id === id)?.ticks ?? 0) !== start) return tx.abort();
        const used = list.reduce((n, x) => n + (x.id === id ? 0 : x.bytes), bytes);
        const fraction = used / (quotaMB * 1024 ** 2);
        if (fraction > 1 && e.ticks > start) return tx.abort();
        if (fraction >= 0.8 && !this.warned) {
          this.warned = true;
          notify("Recording cache over 80%. Export recordings in Settings.");
        }
        if (e.ticks > start) tx.objectStore("chunks").add(chunk, [id, start]);
        sessions.put(e);
      };
      await complete(tx);
      if (!final) return;
      if (dev) {
        try { await archive(e); notify("Recording archived"); }
        catch (err) { notify("Recording queued locally. Retry or export in Settings. " + err); }
      } else if (!header.meta.auto) download(await replay(e), id + ".json");
      else notify("Recording saved locally");
    }).catch(async err => {
      this.failed = true;
      // Keep F5 useful even when local persistence is disabled or full.
      if (!header.meta.auto) {
        try {
          const prefix = start ? await readChunks({ ...e, ticks: start }) : [];
          if (e.ticks > start) prefix.push(chunk);
          download(assemble(header, prefix), id + ".json");
          notify("Local save failed. Manual recording stopped and downloaded.");
          return;
        } catch { /* The browser also refused access to the prefix. */ }
      }
      notify("Recording stopped. Export saved prefixes or raise the quota in Settings. " + err);
    });
    return this.pending;
  }
}

// ZIP32, method 0. Read each Blob incrementally for CRC, retain Blob references.
const crcTable = Uint32Array.from({ length: 256 }, (_, v) => {
  for (let i = 0; i < 8; i++) v = (v >>> 1) ^ ((v & 1) ? 0xedb88320 : 0);
  return v;
});
export async function zip(files: AsyncIterable<[string, Blob]>) {
  const data: BlobPart[] = [], directory: BlobPart[] = [];
  let offset = 0, size = 0, count = 0;
  for await (const [name, file] of files) {
    let crc = -1;
    const reader = file.stream().getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const byte of value) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
    }
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(12, 33, true);
    local.setUint32(14, ~crc, true);
    local.setUint32(18, file.size, true);
    local.setUint32(22, file.size, true);
    local.setUint16(26, name.length, true);
    data.push(local.buffer, name, file);
    const central = new DataView(new ArrayBuffer(46));
    central.setUint32(0, 0x02014b50, true);
    central.setUint16(4, 20, true);
    new Uint8Array(central.buffer, 6, 26).set(new Uint8Array(local.buffer, 4));
    central.setUint32(42, offset, true);
    directory.push(central.buffer, name);
    size += 46 + name.length;
    offset += 30 + name.length + file.size;
    count++;
    if (count >= 65535 || offset + size >= 2 ** 32) throw new Error("Select fewer recordings");
  }
  if (!count) throw new Error("No eligible recordings selected");
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, count, true);
  end.setUint16(10, count, true);
  end.setUint32(12, size, true);
  end.setUint32(16, offset, true);
  return new Blob([...data, ...directory, end.buffer], { type: "application/zip" });
}
export async function exportLocal(list: Entry[]) {
  async function* files(): AsyncGenerator<[string, Blob]> {
    for (const e of list) if (eligible(e)) yield [e.id + ".json", await replay(e)];
  }
  download(await zip(files()), "recordings.zip");
}
