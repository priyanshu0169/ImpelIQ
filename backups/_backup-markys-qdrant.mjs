/**
 * Logical backup of the Markys knowledge collection to the D: drive.
 *
 * Deliberately NOT using Qdrant's snapshot API: that writes the snapshot inside the
 * container's storage, which lives in docker_data.vhdx on the nearly-full C: drive.
 * Scrolling the points out over HTTP and streaming them to D: touches C: not at all.
 *
 * Output is restore-ready: each line is a full point (id, vector, payload), so the
 * collection can be rebuilt with a create-collection + batched upsert.
 */
import fs from 'node:fs';
import path from 'node:path';

const QDRANT = 'http://127.0.0.1:6333';
const COLLECTION = 'shopsage_knowledge';
const OUT_DIR = 'D:\\impel\\backups\\markys-qdrant-20260812';
const BATCH = 200;

fs.mkdirSync(OUT_DIR, { recursive: true });

const info = await (await fetch(`${QDRANT}/collections/${COLLECTION}`)).json();
const expected = info.result?.points_count;
console.log(`collection      : ${COLLECTION}`);
console.log(`status          : ${info.result?.status}`);
console.log(`points expected : ${expected}`);

fs.writeFileSync(
  path.join(OUT_DIR, 'collection-config.json'),
  JSON.stringify(info.result, null, 2),
);

const stream = fs.createWriteStream(path.join(OUT_DIR, 'points.jsonl'), { encoding: 'utf8' });
const write = (line) =>
  stream.write(line) ? Promise.resolve() : new Promise((r) => stream.once('drain', r));

let offset = null;
let written = 0;

for (;;) {
  const response = await fetch(`${QDRANT}/collections/${COLLECTION}/points/scroll`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      limit: BATCH,
      with_payload: true,
      with_vector: true,
      ...(offset === null ? {} : { offset }),
    }),
  });

  if (!response.ok) throw new Error(`scroll failed: ${response.status} ${await response.text()}`);

  const { result } = await response.json();
  for (const point of result.points) {
    await write(`${JSON.stringify(point)}\n`);
    written += 1;
  }

  if (written % 1000 < BATCH) console.log(`  ...${written}/${expected}`);

  offset = result.next_page_offset;
  if (offset === null || offset === undefined) break;
}

await new Promise((resolve, reject) => {
  stream.end(resolve);
  stream.on('error', reject);
});

const bytes = fs.statSync(path.join(OUT_DIR, 'points.jsonl')).size;
const lines = fs.readFileSync(path.join(OUT_DIR, 'points.jsonl'), 'utf8').trimEnd().split('\n');
const withVector = lines.filter((l) => JSON.parse(l).vector?.length === 1536).length;

console.log(`\nwritten         : ${written} points`);
console.log(`file lines      : ${lines.length}`);
console.log(`with 1536-dim vec: ${withVector}`);
console.log(`size            : ${(bytes / 1024 / 1024).toFixed(1)} MB`);
console.log(`location        : ${OUT_DIR}`);
console.log(
  `\nVERIFY          : ${written === expected && lines.length === expected && withVector === expected ? 'PASS - backup is complete' : 'FAIL - counts do not match, do NOT rely on this backup'}`,
);
