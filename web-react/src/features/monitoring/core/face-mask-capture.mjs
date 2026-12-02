// 截图合成：把 overlay canvas（含遮挡贴图/兜底遮挡）等比绘制到导出 canvas。
// 抽成纯函数是为了让「合成顺序 / 变换重置」能被 node --test 断言，组件只负责调用。
//
// 关键坑：camera.ts 的 captureVideo 已对上下文做过 translate + scale(-1,1) 镜像，
// 而 overlay 的内容本身就是镜像帧的内容。若不重置变换直接 drawImage，会二次镜像导致遮挡错位。
// 因此必须 save() → 重置为单位变换 → drawImage(overlay, 0, 0, 导出宽, 导出高) → restore()。
// 这里用导出尺寸作为目标宽高，不假定 overlay 与导出 canvas 同尺寸。
export function composeCaptureOverlay(context, overlayCanvas, exportWidth, exportHeight) {
  context.save();
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.drawImage(overlayCanvas, 0, 0, exportWidth, exportHeight);
  context.restore();
}
