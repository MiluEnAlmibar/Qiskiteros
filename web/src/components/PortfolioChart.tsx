import { useMemo } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Portfolio, Point } from '../types'
import { HelpTip } from './HelpTip'
import { useLocale } from '../locale'

interface Props {
  timeline: string[]
  portfolios: Portfolio[]
  step: number
  yDomain: [number, number]
}

interface TooltipPayloadItem {
  name?: string
  value?: number | string
  color?: string
}

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: TooltipPayloadItem[]
  label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-label">{label}</div>
      {payload.map((item) => (
        <div className="chart-tooltip-row" key={item.name}>
          <span className="swatch" style={{ background: item.color }} />
          <span className="name">{item.name}</span>
          <span className="value mono">{Number(item.value).toFixed(1)}</span>
        </div>
      ))}
    </div>
  )
}

export function PortfolioChart({ timeline, portfolios, step, yDomain }: Props) {
  const { t } = useLocale()
  const lastIndex = Number.isFinite(step)
    ? Math.max(0, Math.min(Math.floor(step), timeline.length - 1))
    : 0

  const data = useMemo<Point[]>(() => {
    return timeline.map((label, idx) => {
      const point: Point = { label }
      for (const p of portfolios) {
        point[p.id] = idx <= lastIndex ? p.values[idx] : null
      }
      return point
    })
  }, [timeline, portfolios, lastIndex])

  return (
    <div className="chart-shell">
      <div className="chart-header">
        <div>
          <h2 className="chart-title">
            {t('Portfolio value over time')}
            <HelpTip
              title={t('Portfolio value over time')}
              description={t("Each line shows how a portfolio's value changed in the historical proxy data, starting from 100. Past performance is not a forecast.")}
            />
          </h2>
          <p className="muted">{t('Base value 100 · monthly steps')}</p>
        </div>
        <div className="chart-date mono">
          {timeline[lastIndex]}
        </div>
      </div>

      <div className="chart-canvas">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 12, right: 18, bottom: 8, left: 4 }}>
            <CartesianGrid stroke="#1c2740" strokeDasharray="3 6" vertical={false} />
            <XAxis
              dataKey="label"
              interval={11}
              tick={{ fill: '#7d8dab', fontSize: 11 }}
              axisLine={{ stroke: '#243049' }}
              tickLine={false}
              minTickGap={18}
            />
            <YAxis
              domain={yDomain}
              tick={{ fill: '#7d8dab', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={44}
            />
            <Tooltip content={<ChartTooltip />} cursor={{ stroke: '#3b4a6b', strokeDasharray: '4 4' }} />
            <ReferenceLine
              x={timeline[lastIndex]}
              stroke="#5b6b85"
              strokeDasharray="3 4"
              ifOverflow="extendDomain"
            />
            {portfolios.map((p) => (
              <Line
                key={p.id}
                type="monotone"
                dataKey={p.id}
                name={p.name}
                stroke={p.color}
                strokeWidth={p.id === 'market' ? 2 : 2.6}
                strokeDasharray={p.id === 'market' ? '6 4' : undefined}
                isAnimationActive={false}
                activeDot={{ r: 5, strokeWidth: 2, stroke: '#0a0e1a' }}
                dot={(props: { cx: number; cy: number; index: number }) => {
                  const { cx, cy, index } = props
                  return index === lastIndex ? (
                    <circle
                      key={`end-${p.id}`}
                      cx={cx}
                      cy={cy}
                      r={4.5}
                      fill={p.color}
                      stroke="#0a0e1a"
                      strokeWidth={2}
                    />
                  ) : (
                    <g key={`hide-${p.id}-${index}`} />
                  )
                }}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
