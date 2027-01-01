import { ArrowUp, Sparkles, X } from 'lucide-react'
import SafeMarkdown from '~/components/safe-markdown'
import { useEffect, useRef, useState } from 'react'
import { m } from '~/paraglide/messages.js'
import { Button } from '~/components/ui/button'
import { Spinner } from '~/components/ui/spinner'
import { cn } from '~/lib/style'
import { usePreferenceProvider } from '~/providers/preference'
import { useSession } from '../session'
import type { Job } from '../hooks/use-transcribe-queue'
import { textSizeClass, type TranscriptViewOptions } from '../hooks/use-transcript-view'

/** Markdown with a blinking caret at the end while text is still arriving. */
function Streaming({ text, size }: { text: string; size: TranscriptViewOptions['textSize'] }) {
	return (
		<div className={cn('prose prose-neutral prose-headings:text-ink max-w-none text-ink dark:prose-invert', textSizeClass[size])}>
			<SafeMarkdown>{text}</SafeMarkdown>
			<span aria-hidden className="ms-0.5 inline-block h-[1em] w-[2px] animate-pulse bg-signal align-text-bottom motion-reduce:animate-none" />
		</div>
	)
}

/**
 * The Summary tab: the summary as it streams in and then as saved, and under it the questions
 * asked about this transcript with their answers. Everything the model writes lands in the
 * project file, so a question answered today is still there next month.
 */
export default function SummaryView({ job, options }: { job: Job; options: TranscriptViewOptions }) {
	const preference = usePreferenceProvider()
	const { summaries } = useSession()
	const [question, setQuestion] = useState('')
	// The question just sent, shown above its answer while the answer streams.
	const [sent, setSent] = useState<string | null>(null)
	const inputRef = useRef<HTMLTextAreaElement>(null)
	const scrollRef = useRef<HTMLDivElement>(null)

	const summarizing = Boolean(summaries.pending[job.id])
	const draft = summaries.drafts[job.id]
	const progress = summaries.progress[job.id]
	const error = summaries.errors[job.id]
	const asking = Boolean(summaries.asking[job.id])
	const answerDraft = summaries.answerDrafts[job.id]
	const thread = job.thread ?? []
	const canAsk = summaries.enabled && job.segments.length > 0

	// Follow the answer as it grows, the way a chat does: the bottom of the page, padding included,
	// so the newest line sits above the floating box.
	useEffect(() => {
		if (asking || thread.length > 0) scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
	}, [asking, answerDraft, thread.length])

	function send() {
		const text = question.trim()
		if (!text || asking) return
		setQuestion('')
		setSent(text)
		void summaries.ask(job, text).finally(() => setSent(null))
		// The box stays where the next question goes.
		inputRef.current?.focus()
	}

	return (
		<div className="relative flex h-full min-h-0 flex-col bg-paper text-ink">
			<div ref={scrollRef} className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto bg-paper text-ink">
				<div dir={preference.textAreaDirection} className={cn('mx-auto w-full max-w-[86ch] px-8 py-10 text-ink xl:max-w-[96ch]', canAsk && 'pb-28')}>
					<p className="mb-8 font-mono text-[10px] font-medium tracking-[0.08em] text-muted-ink uppercase">{m.summaryTab()}</p>

					{summarizing && progress && progress.done < progress.total && (
						<div className="mb-6 space-y-2">
							<p className="flex items-center gap-2 text-sm text-muted-ink">
								<Spinner className="h-3.5 w-3.5 text-ink" />
								{m.summarizeLoading()} · {m.summaryPart({ done: String(progress.done + 1), total: String(progress.total) })}
							</p>
							<div className="h-1 w-48 overflow-hidden rounded-none border border-line bg-metal">
								<div
									className="signal-bar h-full rounded-none transition-[width] duration-200 ease-out motion-reduce:transition-none"
									style={{ width: `${(progress.done / progress.total) * 100}%` }}
								/>
							</div>
						</div>
					)}

					{summarizing && draft ? (
						<Streaming text={draft} size={options.textSize} />
					) : job.summary ? (
						// The models answer in markdown; render it rather than showing the syntax.
						<div
							className={cn(
								'prose prose-neutral prose-headings:text-ink max-w-none text-ink dark:prose-invert',
								textSizeClass[options.textSize],
							)}>
							<SafeMarkdown>{job.summary}</SafeMarkdown>
						</div>
					) : summarizing ? (
						<p className="flex items-center gap-2 text-sm text-muted-ink">
							<Spinner className="h-3.5 w-3.5" />
							{m.summarizeLoading()}
						</p>
					) : error ? (
						<p className="text-sm text-destructive">{error}</p>
					) : null}

					{job.summary && summarizing && !draft && (
						<p className="mt-6 flex items-center gap-2 text-sm text-muted-ink">
							<Spinner className="h-3.5 w-3.5" />
							{m.summarizeLoading()}
						</p>
					)}

					{(thread.length > 0 || asking) && (
						<section className="mt-12 border-t border-line pt-8">
							<p className="mb-5 font-mono text-[10px] font-medium tracking-[0.08em] text-muted-ink uppercase">{m.askTranscript()}</p>

							<div className="space-y-6">
								{thread.map((entry, index) => (
									<div key={index} className="group">
										<div className="flex items-start gap-3">
											<p className="flex-1 rounded-none border border-line bg-metal px-4 py-2.5 text-sm text-ink">{entry.question}</p>
											<button
												type="button"
												onClick={() => summaries.removeThreadEntry(job, index)}
												aria-label={m.removeQuestion()}
												className="mt-2 cursor-pointer rounded-none border border-line bg-paper p-1 text-muted-ink opacity-0 transition-opacity duration-150 group-hover:opacity-100 hover:text-ink focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
												<X className="h-3.5 w-3.5" />
											</button>
										</div>
										<div
											className={cn(
												'prose prose-neutral prose-headings:text-ink mt-3 max-w-none ps-1 text-ink dark:prose-invert',
												textSizeClass[options.textSize],
											)}>
											<SafeMarkdown>{entry.answer}</SafeMarkdown>
										</div>
									</div>
								))}
								{asking && (
									<div>
										{sent && <p className="mb-3 rounded-none border border-line bg-metal px-4 py-2.5 text-sm text-ink">{sent}</p>}
										{answerDraft ? (
											<Streaming text={answerDraft} size={options.textSize} />
										) : (
											<p className="flex items-center gap-2 text-sm text-muted-ink">
												<Spinner className="h-3.5 w-3.5" />
												<Sparkles className="h-3.5 w-3.5" />
											</p>
										)}
									</div>
								)}
							</div>
						</section>
					)}
				</div>
			</div>

			{canAsk && (
				// Floats over the end of the page like a chat box, so the question is always one keystroke away.
				<div dir={preference.textAreaDirection} className="pointer-events-none absolute inset-x-0 bottom-0 border-t border-line bg-paper pt-3 pb-5">
					<form
						onSubmit={(event) => {
							event.preventDefault()
							send()
						}}
						className="pointer-events-auto mx-auto flex w-[calc(100%-4rem)] max-w-[calc(86ch-4rem)] items-end gap-2 rounded-none border border-line bg-paper px-3 py-2 shadow-hard focus-within:border-signal xl:max-w-[calc(96ch-4rem)]">
						<textarea
							ref={inputRef}
							value={question}
							onChange={(event) => setQuestion(event.target.value)}
							onKeyDown={(event) => {
								if (event.key === 'Enter' && !event.shiftKey) {
									event.preventDefault()
									send()
								}
							}}
							rows={1}
							placeholder={m.askPlaceholder()}
							className="max-h-32 min-h-[28px] flex-1 resize-none rounded-none bg-transparent py-1 text-sm text-ink outline-none placeholder:text-muted-ink focus:ring-2 focus:ring-signal/25"
						/>
						<Button
							type="submit"
							size="iconSm"
							className="h-7 w-7 shrink-0 rounded-none bg-signal text-on-signal shadow-hard-sm hover:bg-signal/90 hover:text-on-signal"
							disabled={!question.trim() || asking}
							aria-label={m.askSend()}>
							{asking ? <Spinner className="h-3.5 w-3.5" /> : <ArrowUp className="h-3.5 w-3.5" />}
						</Button>
					</form>
				</div>
			)}
		</div>
	)
}
