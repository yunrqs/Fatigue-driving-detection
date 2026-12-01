// 贴图加载：会话启动时一次性预加载 14 张贴图，建立模块级索引。
// 状态切换只换引用（select），不重复加载；缺图/解码失败有显式状态，供绘制层走不透明兜底。
import { FROG_SLOT_KEYS, FROG_SLOT_PATHS } from './face-mask-slots.mjs';

/** 单张贴图的加载状态。 */
export const IMAGE_STATUS = Object.freeze({
  pending: 'pending',
  loaded: 'loaded',
  failed: 'failed',
});

function defaultImageFactory() {
  return new Image();
}

/**
 * 建立 14 个槽位的索引。imageFactory 可注入：浏览器用默认 new Image()，
 * 单测注入 stub 以验证加载与失败行为，避免依赖 DOM。
 */
export function createFrogImageIndex(imageFactory = defaultImageFactory) {
  const entries = new Map();
  for (const key of FROG_SLOT_KEYS) {
    const src = FROG_SLOT_PATHS[key];
    const entry = { key, src, image: null, status: IMAGE_STATUS.pending };
    const image = imageFactory();
    entry.image = image;
    image.onload = () => { entry.status = IMAGE_STATUS.loaded; };
    image.onerror = () => { entry.status = IMAGE_STATUS.failed; };
    image.src = src; // 赋值即触发加载/解码
    entries.set(key, entry);
  }
  return {
    entries,
    keys() { return [...entries.keys()]; },
    get(key) { return entries.get(key) ?? null; },
    statusOf(key) { return entries.has(key) ? entries.get(key).status : 'missing'; },
    // 图片是否真正可用于 drawImage：必须 loaded、complete 且解码出尺寸。
    isDrawable(key) {
      const entry = entries.get(key);
      if (!entry || entry.status !== IMAGE_STATUS.loaded) return false;
      const image = entry.image;
      return Boolean(image && image.complete && image.naturalWidth > 0);
    },
    // 未成功加载的槽位清单，供「缺图可检出」与绘制层兜底使用。
    missingKeys() {
      return [...entries.entries()]
        .filter(([, entry]) => entry.status !== IMAGE_STATUS.loaded)
        .map(([key]) => key);
    },
  };
}

/**
 * 会话级 loader：ensureLoaded() 幂等，多次调用只在第一次建立索引。
 * 状态切换只走 select()/statusOf()，不触发第二次加载。
 */
export function createFrogImageLoader(imageFactory = defaultImageFactory) {
  let index = null;
  let loadCalls = 0;
  function ensureLoaded() {
    if (index) return index;
    loadCalls += 1;
    index = createFrogImageIndex(imageFactory);
    return index;
  }
  return {
    ensureLoaded,
    get loadCalls() { return loadCalls; },
    keys() { return ensureLoaded().keys(); },
    statusOf(key) { return ensureLoaded().statusOf(key); },
    isDrawable(key) { return ensureLoaded().isDrawable(key); },
    missingKeys() { return ensureLoaded().missingKeys(); },
    /** 只取已解码的 Image 引用；不可用返回 null，由绘制层画不透明兜底。 */
    select(key) {
      const idx = ensureLoaded();
      if (!idx.isDrawable(key)) return null;
      return idx.get(key).image;
    },
  };
}

// 模块级单例：组件在会话启动时（摄像头开启前后均可）调用一次即可。
let sharedLoader = null;
export function getFrogImageLoader() {
  if (!sharedLoader) {
    sharedLoader = createFrogImageLoader();
    sharedLoader.ensureLoaded();
  }
  return sharedLoader;
}
