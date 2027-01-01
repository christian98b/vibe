import { useEffect, useMemo, useState } from 'react'
import { m } from '../paraglide/messages.js'
import Heart from '~/icons/Heart'

interface Supporter {
	id: string
	name: string
	message: string | null
	time_ago: string
}

function SupporterCard({ supporter }: { supporter: Supporter }) {
	return (
		<figure className="rounded-none border border-line bg-paper p-5 text-ink shadow-hard-sm">
			<blockquote className="line-clamp-4 text-[14px] leading-6 break-words text-ink">{supporter.message}</blockquote>
			<figcaption className="mt-4 flex items-center gap-2">
				<Heart className="size-3 shrink-0 text-muted-ink" />
				<span className="truncate text-[13px] font-medium text-ink">{supporter.name}</span>
				<span className="ms-auto shrink-0 text-[12px] text-muted-ink">{supporter.time_ago}</span>
			</figcaption>
		</figure>
	)
}

function MarqueeColumn({ supporters, duration, className }: { supporters: Supporter[]; duration: number; className?: string }) {
	return (
		<div className={`relative h-full overflow-hidden ${className ?? ''}`}>
			<div
				className="animate-marquee-up flex flex-col gap-4 [contain:layout_paint] [will-change:transform] motion-reduce:!transform-none motion-reduce:!animate-none"
				style={{ animationDuration: `${duration}s` }}>
				{supporters.map((s) => (
					<SupporterCard key={s.id} supporter={s} />
				))}
				{supporters.map((s) => (
					<SupporterCard key={`dup-${s.id}`} supporter={s} />
				))}
			</div>
		</div>
	)
}

export default function WallOfLove() {
	const [supporters, setSupporters] = useState<Supporter[]>([])

	useEffect(() => {
		const controller = new AbortController()
		fetch('/vibe/kofi-supporters.json', { signal: controller.signal })
			.then((res) => res.json())
			.then((data: Supporter[]) => {
				const withMessages = data.filter((s) => s.message).slice(0, 36)
				setSupporters(withMessages)
			})
			.catch((error: unknown) => {
				if ((error as Error).name !== 'AbortError') return
			})
		return () => controller.abort()
	}, [])

	const columns = useMemo(() => {
		if (supporters.length === 0) return []
		const third = Math.ceil(supporters.length / 3)
		return [supporters.slice(0, third), supporters.slice(third, third * 2), supporters.slice(third * 2)]
	}, [supporters])

	if (supporters.length === 0) return null

	const durations = [60, 80, 50]

	return (
		<section className="mt-20 w-full border-t border-line pt-10 [contain-intrinsic-size:0_700px] [content-visibility:auto] lg:mt-28">
			<div className="mb-10 flex flex-col items-center gap-4 text-center">
				<p className="eyebrow text-ink">04 / {m['support-vibe']()}</p>
				<span className="flex size-9 items-center justify-center rounded-none border border-line bg-signal text-on-signal shadow-hard-sm">
					<Heart className="size-4 fill-current text-current" />
				</span>
				<h2 className="max-w-[24ch] text-center text-[2rem] leading-[1.05] font-semibold tracking-[-0.03em] text-ink text-balance lg:text-[2.5rem]">
					{m['loved-by-thousands']()}
				</h2>
			</div>
			{/* Mobile: single column vertical marquee */}
			<div dir="ltr" className="group relative h-[450px] overflow-hidden md:hidden [&:hover_.animate-marquee-up]:pause">
				<MarqueeColumn supporters={supporters} duration={120} />
			</div>
			{/* Desktop: 3 columns */}
			<div dir="ltr" className="relative hidden overflow-hidden md:block">
				<div className="group grid h-[600px] grid-cols-3 gap-4 [&:hover_.animate-marquee-up]:pause">
					{columns.map((col, i) => (
						<MarqueeColumn key={i} supporters={col} duration={durations[i]} />
					))}
				</div>
			</div>
		</section>
	)
}
