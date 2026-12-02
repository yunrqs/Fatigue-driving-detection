export const GAZE_HEATMAP_COLUMNS = 12;
export const GAZE_HEATMAP_ROWS = 8;
export const GAZE_HEATMAP_CELL_COUNT = GAZE_HEATMAP_COLUMNS * GAZE_HEATMAP_ROWS;

export function gazeHeatmapCellIndex(x: number, y: number): number | null {
  if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x >= 1 || y < 0 || y >= 1) return null;
  const column = Math.min(GAZE_HEATMAP_COLUMNS - 1, Math.floor(x * GAZE_HEATMAP_COLUMNS));
  const row = Math.min(GAZE_HEATMAP_ROWS - 1, Math.floor(y * GAZE_HEATMAP_ROWS));
  return row * GAZE_HEATMAP_COLUMNS + column;
}

export default function GazeHeatmap({ counts, pointCount }: { counts: number[]; pointCount: number }) {
  const maximum = Math.max(1, ...counts);

  return (
    <div className="gaze-heatmap" role="img" aria-label={`视线热区图，${pointCount} 个落点`}>
      <div className="gaze-heatmap-grid">
        {counts.map((count, index) => (
          <span
            key={index}
            title={`${count} 个落点`}
            style={{ backgroundColor: `rgba(255, 107, 107, ${count ? 0.12 + 0.78 * count / maximum : 0.035})` }}
          />
        ))}
      </div>
      <div className="gaze-heatmap-axis"><span>左</span><span>视线落点密度</span><span>右</span></div>
    </div>
  );
}
