import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type PropsWithChildren,
} from 'react'
import { useLocale } from '../locale'
import { askChatbot } from '../api'

interface Message {
  role: 'assistant' | 'user'
  text: string
}

interface ChatbotContextValue {
  openChat: (prompt?: string) => void
}

const ChatbotContext = createContext<ChatbotContextValue | null>(null)

const TOPICS = [
  {
    keywords: ['buy', 'sell', 'should i invest', 'what should i invest', 'recommend a stock', 'comprar', 'vender', 'invertir', 'acheter', 'investir dans', 'devrais-je investir'],
    answer:
      'I can explain investing concepts, but I can’t choose securities or give personal financial advice. This demo compares model portfolios using historical proxy data; past performance and optimizer results do not predict future returns. Consider your goals, time horizon, and ability to absorb losses, and consult a qualified adviser for personal guidance.',
  },
  {
    keywords: ['diversif', 'spread risk', 'concentration', 'diversificar', 'diversificación', 'concentración', 'diversification', 'répartir le risque', 'concentration'],
    answer:
      'Diversification means spreading investments across assets that do not all move the same way. It can reduce the effect of a single holding, but it cannot remove market-wide risk or guarantee a profit. Correlation is one way to see how similarly assets have moved in the data.',
  },
  {
    keywords: ['correlation', 'correlated', 'move together', 'correlación', 'correlacion', 'corrélation', 'évoluer ensemble'],
    answer:
      'Correlation describes how two assets have moved together in the measured period: +1 means they moved in lockstep, 0 means no linear relationship, and −1 means they moved in opposite directions. Historical correlation can change and is not a guarantee of future behavior.',
  },
  {
    keywords: ['expected return', 'return estimate', 'returns', 'rendimiento esperado', 'rentabilidad esperada', 'rendimiento', 'rendement attendu', 'rendements'],
    answer:
      'Expected return is an estimate based on the average returns in the selected dataset. It is an input to the optimizer, not a promised outcome; estimates can be noisy and actual returns may be very different.',
  },
  {
    keywords: ['volatility', 'portfolio risk', 'risk', 'volatilidad', 'riesgo', 'volatilité', 'risque'],
    answer:
      'Here, risk is represented by volatility: how much returns varied in the data. A higher value means a wider range of historical outcomes, not a complete measure of risk and not a prediction of future losses.',
  },
  {
    keywords: ['sharpe'],
    answer:
      'The Sharpe ratio compares return above a reference rate with volatility. A higher historical value indicates more return per unit of measured volatility in that sample, but it can be unstable and does not guarantee better future performance.',
  },
  {
    keywords: ['mean variance', 'mean-variance', 'utility', 'risk aversion', 'media-varianza', 'aversión al riesgo', 'aversión', 'moyenne-variance', 'aversion au risque'],
    answer:
      'Mean-variance optimization balances estimated return against variance (a measure of volatility). Risk aversion controls how strongly volatility is penalized: increasing it generally favors lower-volatility choices, all else equal. The result depends on the assumptions and input estimates.',
  },
  {
    keywords: ['qaoa', 'quantum optimization', 'optimisation quantique'],
    answer:
      'QAOA (the Quantum Approximate Optimization Algorithm) encodes a discrete optimization problem into a quantum circuit. It alternates problem-dependent and mixing operations, then samples candidate solutions. In this app, Qiskit simulates the circuit; this is an educational comparison, not evidence that quantum hardware outperforms classical methods.',
  },
  {
    keywords: ['qubit', 'quantum bit', 'cúbit', 'qubit'],
    answer:
      'A qubit is a quantum two-level system. Before measurement it can be in a superposition of the states conventionally called 0 and 1, with measurement probabilities determined by its state. It is not simply a classical bit that is both 0 and 1.',
  },
  {
    keywords: ['superposition', 'superposición'],
    answer:
      'Superposition is a quantum state that combines possible measurement outcomes with complex probability amplitudes. A measurement returns one outcome, with probabilities set by those amplitudes. It is one ingredient used by quantum algorithms, not a way to read many answers at once.',
  },
  {
    keywords: ['entangl', 'entrelazamiento', 'intrication'],
    answer:
      'Entanglement is a relationship between quantum systems whose joint state cannot be described as independent states for each part. Measurements can show correlations that have no classical counterpart, but they do not enable faster-than-light communication.',
  },
  {
    keywords: ['quantum', 'mechanics', 'wavefunction', 'measurement', 'cuántica', 'mecánica cuántica', 'función de onda', 'medición', 'quantique', 'mécanique quantique', 'fonction d’onde', 'mesure'],
    answer:
      'Quantum mechanics is the framework physicists use to describe matter and light at very small scales. It predicts measurement outcomes probabilistically using a system’s quantum state. Ask me about a specific idea such as qubits, superposition, entanglement, or QAOA.',
  },
  {
    keywords: ['portfolio', 'holdings', 'swap', 'advisor', 'adviser', 'cartera', 'posiciones', 'cambio', 'asesor', 'portefeuille', 'positions', 'échange', 'conseiller'],
    answer:
      'A portfolio is a collection of investments. This advisor compares equal-weight holdings using estimated return and risk, then searches for one-for-one swaps under that model. It is a historical, in-sample educational tool—not individualized financial advice or a forecast.',
  },
]

function answerQuestion(question: string): string {
  const normalized = question.toLowerCase()
  const match = TOPICS
    .map((topic) => ({
      topic,
      score: topic.keywords.reduce(
        (score, keyword) => score + (normalized.includes(keyword) ? keyword.length : 0),
        0,
      ),
    }))
    .reduce((best, candidate) => candidate.score > best.score ? candidate : best)

  if (match.score > 0) return match.topic.answer
  return 'I can help with general investing and quantum-mechanics concepts, including diversification, correlation, volatility, QAOA, qubits, superposition, and entanglement. Try asking about one of those topics. I can’t provide personal investment recommendations.'
}

export function useChatbot(): ChatbotContextValue {
  const context = useContext(ChatbotContext)
  if (!context) throw new Error('useChatbot must be used within ChatbotProvider')
  return context
}

export function ChatbotProvider({ children }: PropsWithChildren) {
  const { t } = useLocale()
  const [isOpen, setIsOpen] = useState(false)
  const [draft, setDraft] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [messages, setMessages] = useState<Message[]>([])
  const conversationRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const openChat = useCallback((prompt = '') => {
    setDraft(prompt)
    setIsOpen(true)
    window.setTimeout(() => inputRef.current?.focus(), 0)
  }, [])

  const submitQuestion = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const question = draft.trim()
    if (!question || isSending) return
    setMessages((current) => [...current, { role: 'user', text: question }])
    setDraft('')
    setIsSending(true)
    try {
      const answer = await askChatbot(question)
      setMessages((current) => [
        ...current,
        { role: 'assistant', text: answer ?? t(answerQuestion(question)) },
      ])
    } catch (cause: unknown) {
      console.error('Chatbot request failed.', cause)
      setMessages((current) => [
        ...current,
        { role: 'assistant', text: t('The assistant could not answer right now. Please try again.') },
      ])
    } finally {
      setIsSending(false)
    }
  }

  useEffect(() => {
    conversationRef.current?.scrollTo({
      top: conversationRef.current.scrollHeight,
      behavior: 'smooth',
    })
  }, [messages, isOpen])

  return (
    <ChatbotContext.Provider value={{ openChat }}>
      {children}
      <div className="chatbot">
        {isOpen && (
          <section className="chat-panel" aria-label={t('Investing and quantum guide')}>
            <header className="chat-header">
              <div>
                <strong>{t('Ask the guide')}</strong>
                <span>{t('Investing · Quantum mechanics')}</span>
              </div>
              <button
                type="button"
                className="chat-close"
                aria-label={t('Close chat')}
                onClick={() => setIsOpen(false)}
              >
                ×
              </button>
            </header>
            <div className="chat-messages" ref={conversationRef} aria-live="polite">
              <p className="chat-message assistant">{t('Hi! Ask me about investing concepts or quantum mechanics. I’m an educational guide, not a financial adviser.')}</p>
              {messages.map((message, index) => (
                <p className={`chat-message ${message.role}`} key={`${index}-${message.role}`}>
                  {message.text}
                </p>
              ))}
            </div>
            <form className="chat-form" onSubmit={submitQuestion}>
              <input
                ref={inputRef}
                value={draft}
                maxLength={4000}
                disabled={isSending}
                onChange={(event) => setDraft(event.target.value)}
                placeholder={t('Ask a question…')}
                aria-label={t('Ask a question about investing or quantum mechanics')}
              />
              <button className="btn btn-primary" type="submit" disabled={!draft.trim() || isSending}>
                {t(isSending ? 'Thinking…' : 'Send')}
              </button>
            </form>
            <p className="chat-disclaimer">
              {t('Educational information only—not financial advice.')}
            </p>
          </section>
        )}
      </div>
    </ChatbotContext.Provider>
  )
}
