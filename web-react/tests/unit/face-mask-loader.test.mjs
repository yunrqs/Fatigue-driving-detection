// 加载模块单测：用注入的 Image 桩替代 DOM，验证索引键齐全、加载失败有显式状态、
// 以及状态切换/重复 ensureLoaded 不会触发第二次加载。
import test from 'node:test';
import assert from 'node:assert/strict';
import { FROG_SLOT_KEYS, FROG_SLOT_PATHS } from '../../src/features/monitoring/core/face-mask-slots.mjs';
import {
  IMAGE_STATUS,
  createFrogImageIndex,
  createFrogImageLoader,
} from '../../src/features/monitoring/core/face-mask-loader.mjs';

// Image 桩：记录创建次数，_settle 模拟浏览器加载/解码成功与失败。
function makeFactory() {
  const created = [];
  const factory = () => {
    const image = {
      onload: null,
      onerror: null,
      src: '',
      complete: false,
      naturalWidth: 0,
      _settle(ok) {
        if (ok) {
          this.complete = true;
          this.naturalWidth = 1024;
          if (this.onload) this.onload();
        } else if (this.onerror) {
          this.onerror();
        }
      },
    };
    created.push(image);
    return image;
  };
  return { factory, created };
}

test('索引键齐全，初始为 pending，且每张 src 指向对应槽位路径', () => {
  const { factory, created } = makeFactory();
  const index = createFrogImageIndex(factory);
  assert.equal(index.keys().length, 14);
  assert.deepEqual(index.keys(), [...FROG_SLOT_KEYS]);
  assert.equal(created.length, 14);
  for (const key of FROG_SLOT_KEYS) {
    assert.equal(index.statusOf(key), IMAGE_STATUS.pending);
    assert.equal(index.isDrawable(key), false);
    assert.equal(index.get(key).src, FROG_SLOT_PATHS[key]);
  }
  assert.equal(index.missingKeys().length, 14);
});

test('全部解码成功后无缺图，槽位均可绘制', () => {
  const { factory, created } = makeFactory();
  const index = createFrogImageIndex(factory);
  created.forEach((image) => image._settle(true));
  assert.equal(index.missingKeys().length, 0);
  for (const key of FROG_SLOT_KEYS) {
    assert.equal(index.statusOf(key), IMAGE_STATUS.loaded);
    assert.equal(index.isDrawable(key), true);
  }
});

test('某槽位解码失败时有显式 failed 状态、不可绘制、select 返回 null', () => {
  const { factory, created } = makeFactory();
  const loader = createFrogImageLoader(factory);
  loader.ensureLoaded(); // 先建立索引，再模拟各槽位加载结果
  const failedIndex = 3;
  const failedKey = FROG_SLOT_KEYS[failedIndex];
  created.forEach((image, i) => image._settle(i !== failedIndex));

  assert.equal(loader.statusOf(failedKey), IMAGE_STATUS.failed);
  assert.equal(loader.isDrawable(failedKey), false);
  assert.equal(loader.select(failedKey), null);
  assert.ok(loader.missingKeys().includes(failedKey));
  // 其余槽位仍可正常引用，失败只影响自身。
  assert.notEqual(loader.select(FROG_SLOT_KEYS[0]), null);
});

test('状态切换与重复 ensureLoaded 不触发第二次加载调用', () => {
  const { factory, created } = makeFactory();
  const loader = createFrogImageLoader(factory);
  assert.equal(loader.loadCalls, 0);
  loader.ensureLoaded();
  assert.equal(created.length, 14);
  assert.equal(loader.loadCalls, 1);
  created.forEach((image) => image._settle(true));

  // 模拟一次会话里状态在多个槽位间反复切换。
  for (const key of [...FROG_SLOT_KEYS].reverse()) loader.select(key);
  loader.ensureLoaded();
  loader.statusOf(FROG_SLOT_KEYS[0]);
  loader.missingKeys();
  for (const key of FROG_SLOT_KEYS) loader.select(key);

  assert.equal(created.length, 14, '不得再次创建 Image');
  assert.equal(loader.loadCalls, 1, 'ensureLoaded 必须幂等');
});
