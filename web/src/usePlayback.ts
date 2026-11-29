import { useCallback, useEffect, useRef, useState } from 'react'

const BASE_DURATION_MS = 14000

function clampStep(value: number, maxStep: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.max(0, Math.min(maxStep, value))
}

export function usePlayback(maxStep: number, initialSpeed = 1) {
  const [step, setStep] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(initialSpeed)
  const stepRef = useRef(0)

  useEffect(() => {
    if (!playing || maxStep <= 0) return

    let raf = 0
    let last = performance.now()
    const durationMs = Math.max(1, BASE_DURATION_MS / speed)

    const tick = (now: number) => {
      const elapsed = Math.max(0, now - last)
      last = now
      const next = clampStep(
        stepRef.current + (elapsed / durationMs) * maxStep,
        maxStep,
      )
      stepRef.current = next
      setStep(next)

      if (next >= maxStep) {
        setPlaying(false)
        return
      }
      raf = requestAnimationFrame(tick)
    }

    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, maxStep])

  const play = useCallback(() => {
    if (stepRef.current >= maxStep) {
      stepRef.current = 0
      setStep(0)
    }
    setPlaying(true)
  }, [maxStep])

  const pause = useCallback(() => setPlaying(false), [])

  const toggle = useCallback(() => {
    if (playing) pause()
    else play()
  }, [playing, play, pause])

  const reset = useCallback(() => {
    setPlaying(false)
    stepRef.current = 0
    setStep(0)
  }, [])

  const seek = useCallback((value: number) => {
    setPlaying(false)
    const clamped = clampStep(value, maxStep)
    stepRef.current = clamped
    setStep(clamped)
  }, [maxStep])

  return { step, playing, speed, setSpeed, play, pause, toggle, reset, seek }
}
