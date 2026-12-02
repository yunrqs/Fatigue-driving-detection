// 槽位清单与资源文件的一致性校验：把「14 个槽位齐全」变成可执行断言，
// 任一张贴图缺失都会在测试里暴露，而不是等运行时漏挡。
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  FROG_EMOTIONS,
  FROG_EYE_STATES,
  FROG_SLOT_KEYS,
  FROG_SLOT_PATHS,
  faceMaskSlotKey,
  faceMaskSlotPath,
} from '../../src/features/monitoring/core/face-mask-slots.mjs';

const publicDir = fileURLToPath(new URL('../../public/', import.meta.url));
const maskDir = fileURLToPath(new URL('../../public/frog-mask/', import.meta.url));

// 7 种情绪 × 2 种眼部状态 = 14 个槽位，且互不重复。
test('14 个槽位 key 齐全、无重复，覆盖全部 7×2 组合', () => {
  assert.equal(FROG_EMOTIONS.length, 7);
  assert.equal(FROG_EYE_STATES.length, 2);
  assert.equal(FROG_SLOT_KEYS.length, 14);
  assert.equal(new Set(FROG_SLOT_KEYS).size, 14);

  for (const emotion of FROG_EMOTIONS) {
    for (const eye of FROG_EYE_STATES) {
      assert.ok(FROG_SLOT_KEYS.includes(faceMaskSlotKey(emotion, eye)));
    }
  }
  // 中性必须有专属槽位，不能被静默降级到别的情绪。
  assert.ok(FROG_SLOT_KEYS.includes('neutral-open'));
  assert.ok(FROG_SLOT_KEYS.includes('neutral-closed'));
});

// 每条路径非空、命名规范，且指向资源目录里真实存在的 PNG 文件。
test('每个槽位路径非空、命名符合 frog-<key>.png 且指向实际文件', () => {
  assert.equal(Object.keys(FROG_SLOT_PATHS).length, 14);
  for (const key of FROG_SLOT_KEYS) {
    const path = FROG_SLOT_PATHS[key];
    assert.equal(typeof path, 'string');
    assert.ok(path.length > 0, `${key} 路径为空`);
    assert.equal(path, faceMaskSlotPath(key));
    assert.match(path, /^\/frog-mask\/frog-[a-z]+-[a-z]+\.png$/);

    const filePath = fileURLToPath(new URL(`../../public${path}`, import.meta.url));
    assert.ok(existsSync(filePath), `${key} 缺少贴图文件 ${path}`);
  }
});

// 资源目录里恰有 14 张贴图，不多不少，且文件名与槽位一一对应。
test('资源目录恰有 14 张 PNG，文件名与槽位一一对应', () => {
  assert.ok(existsSync(maskDir), '缺少 public/frog-mask 目录');
  const files = readdirSync(maskDir).filter((name) => name.endsWith('.png'));
  assert.equal(files.length, 14);
  const expected = FROG_SLOT_KEYS.map((key) => `frog-${key}.png`);
  assert.deepEqual(files.slice().sort(), expected.slice().sort());
  assert.ok(existsSync(publicDir));
});
