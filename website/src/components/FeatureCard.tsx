import type { LucideIcon } from 'lucide-react'
import { Sparkles } from 'lucide-react'
import { m } from '~/paraglide/messages.js'

interface FeatureCardProps {
	title: string
	description: string
	videoURL?: string
	imageURL?: string
	icon?: LucideIcon
}

export default function FeatureCard({ title, description, videoURL, imageURL, icon: Icon = Sparkles }: FeatureCardProps) {
	return (
		<article className="group relative flex h-full flex-col gap-5 overflow-hidden rounded-none border border-line bg-paper p-6 text-ink shadow-hard-sm transition-[box-shadow,border-color] duration-150 hover:border-ink hover:shadow-hard sm:p-7">
			<span className="flex size-11 shrink-0 items-center justify-center rounded-none border border-line bg-metal text-ink shadow-hard-sm transition-colors duration-150 group-hover:bg-signal group-hover:text-on-signal">
				<Icon className="size-[18px]" strokeWidth={1.75} aria-hidden />
			</span>

			<div className="flex flex-col gap-2.5 text-start">
				<h3 className="text-[17px] font-semibold leading-snug tracking-[-0.015em] text-ink">{title}</h3>
				<p className="text-[14.5px] leading-[1.65] text-muted-ink">{description}</p>
			</div>

			{/* The media runs to the card edges — inset, it reads as a thumbnail rather than a screenshot. */}
			{(imageURL || videoURL) && (
				<div className="-mx-6 -mb-6 mt-auto border-t border-line bg-metal sm:-mx-7 sm:-mb-7">
					{imageURL ? (
						<img src={`/vibe${imageURL}`} alt={m.image()} loading="lazy" className="block aspect-[16/9] w-full object-cover object-top" />
					) : (
						<video src={`/vibe${videoURL}`} controls className="block aspect-[16/9] w-full object-cover" />
					)}
				</div>
			)}
		</article>
	)
}
