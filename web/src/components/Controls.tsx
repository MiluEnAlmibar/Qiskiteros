import { useLocale } from '../locale'

interface Props {
  playing: boolean
  step: number
  maxStep: number
  speed: number
  onToggle: () => void
  onReset: () => void
  onSeek: (step: number) => void
  onSpeedChange: (speed: number) => void
  currentLabel: string
}

const SPEEDS = [0.5, 1, 2]

export function Controls({
  playing,
  step,
  maxStep,
  speed,
  onToggle,
  onReset,
  onSeek,
  onSpeedChange,
  currentLabel,
}: Props) {
  const { t } = useLocale()
  const progress = maxStep <= 0 || !Number.isFinite(step)
    ? 0
    : Math.max(0, Math.min(100, (step / maxStep) * 100))

  return (
    <div className="controls">
      <div className="controls-buttons">
        <button className="btn btn-primary" onClick={onToggle} type="button">
          {playing ? (
            <>
              <span className="icon">❚❚</span> {t('Pause')}
            </>
          ) : (
            <>
              <span className="icon">{step >= maxStep ? '↺' : '▶'}</span>{' '}
              {t(step >= maxStep ? 'Replay' : 'Play')}
            </>
          )}
        </button>
        <button className="btn" onClick={onReset} type="button">
          <span className="icon">↺</span> {t('Reset')}
        </button>
      </div>

      <div className="scrubber">
        <input
          type="range"
          min={0}
          max={Math.max(1, Math.round(maxStep))}
          step={1}
          value={Math.round(step)}
          onChange={(e) => onSeek(Number(e.target.value))}
          aria-label={t('Timeline scrubber')}
          style={{ ['--progress' as string]: `${progress}%` }}
        />
        <div className="scrubber-meta">
          <span className="mono">{currentLabel}</span>
          <span className="muted mono">
            {Math.round(progress)}%
          </span>
        </div>
      </div>

      <div className="speed">
        <span className="muted">{t('Speed')}</span>
        <div className="speed-options">
          {SPEEDS.map((s) => (
            <button
              key={s}
              type="button"
              className={`chip ${speed === s ? 'chip-active' : ''}`}
              onClick={() => onSpeedChange(s)}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
