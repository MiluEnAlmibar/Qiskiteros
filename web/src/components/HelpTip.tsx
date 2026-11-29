import { useId, useState } from 'react'
import { useChatbot } from './Chatbot'
import { useLocale } from '../locale'

interface Props {
  title: string
  description: string
  prompt?: string
}

export function HelpTip({ title, description, prompt }: Props) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const { openChat } = useChatbot()
  const { t } = useLocale()
  const localizedTitle = t(title)
  const localizedDescription = t(description)

  return (
    <span className={`concept-help${open ? ' is-open' : ''}`}>
      <button
        type="button"
        className="concept-help-trigger"
        aria-label={t('Learn about {title}', { title: localizedTitle.toLowerCase() })}
        aria-expanded={open}
        aria-haspopup="true"
        aria-controls={id}
        onClick={() => setOpen((current) => !current)}
        onBlur={(event) => {
          if (!event.currentTarget.parentElement?.contains(event.relatedTarget as Node | null)) {
            setOpen(false)
          }
        }}
      >
        ?
      </button>
      <span
        className="concept-help-card"
        id={id}
        role="group"
        aria-label={t('{title} explanation', { title: localizedTitle })}
      >
        <strong>{localizedTitle}</strong>
        <span>{localizedDescription}</span>
        <button
          type="button"
          className="concept-help-ask"
          onClick={() => openChat(prompt ?? t('Can you explain {title}?', { title: localizedTitle.toLowerCase() }))}
        >
          {t('Ask the guide')} <span aria-hidden="true">→</span>
        </button>
      </span>
    </span>
  )
}
