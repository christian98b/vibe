import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Info } from 'lucide-react'
import CopyButton from '~/components/CopyButton'
import LanguageCombobox, { matchesQuery, type LanguageGroup, type LanguageOption } from '~/components/LanguageCombobox'
import { buttonVariants } from '~/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '~/components/ui/popover'
import { cn } from '~/lib/style'
import latestRelease from '~/lib/latest_release.json'
import {
	ANY_LANGUAGE,
	catalogLanguages,
	deepLink,
	defaultLanguage,
	describe,
	formatSize,
	languageFromParam,
	modelsFor,
	needsNewerApp,
	type Model,
} from '~/lib/models'
import { m } from '~/paraglide/messages.js'
import { getLocale, getTextDirection, type Locale } from '~/paraglide/runtime.js'

const latestVersion = latestRelease.version.replace(/^v/, '')

function nameOf(names: Intl.DisplayNames, code: string) {
	try {
		return names.of(code) ?? code
	} catch {
		return code
	}
}

/** Each language in the site's language, findable by its English name and by its own. */
function languageOptions(locale: string): LanguageOption[] {
	const localized = new Intl.DisplayNames([locale], { type: 'language' })
	const english = new Intl.DisplayNames(['en'], { type: 'language' })
	return catalogLanguages
		.map((code) => ({
			code,
			label: nameOf(localized, code),
			keywords: [nameOf(english, code), nameOf(new Intl.DisplayNames([code], { type: 'language' }), code)],
		}))
		.sort((a, b) => a.label.localeCompare(b.label, locale))
}

function LanguagePicker({ value, onSelect, locale }: { value: string; onSelect: (code: string) => void; locale: string }) {
	const [query, setQuery] = useState('')
	const any = useMemo<LanguageOption>(
		() => ({ code: ANY_LANGUAGE, label: m.modelsAnyLanguage(), keywords: ['any', 'all', 'multilingual'], globe: true, emphasis: true }),
		[locale],
	)
	const options = useMemo(() => languageOptions(locale), [locale])
	const needle = query.trim().toLowerCase()
	// Browsing: the likely choices first (any language, then the language the site is read in),
	// then the rest by name. Typing: one flat list of matches.
	const groups = useMemo<LanguageGroup[]>(() => {
		if (needle) return [{ label: null, items: [any, ...options].filter((option) => matchesQuery(option, needle)) }]
		const own = locale.split('-')[0].toLowerCase()
		return [
			{ label: null, items: [any, ...options.filter((option) => option.code === own)] },
			{ label: null, items: options.filter((option) => option.code !== own) },
		]
	}, [any, options, needle, locale])
	const current = [any, ...options].find((option) => option.code === value) ?? any

	return (
		<div className="w-full sm:w-64">
			<p className="eyebrow mb-2 text-muted-ink">{m.modelsLanguageLabel()}</p>
			<LanguageCombobox
				value={value}
				onSelect={onSelect}
				groups={groups}
				query={query}
				onQueryChange={setQuery}
				triggerLabel={current.label}
				searchLabel={m.modelsSearchLanguage()}
				ariaLabel={m.modelsLanguageLabel()}
				emptyLabel={m.modelsNoLanguage()}
			/>
		</div>
	)
}

/**
 * A translated pattern with one slot ("by {publisher}", "{publisher} 제공"), laid out as separate
 * isolated pieces so the Latin value in the slot cannot reorder the words around it.
 */
function Slotted({ pattern, children }: { pattern: (slot: string) => string; children: React.ReactNode }) {
	const [before, after] = pattern('\u0000')
		.split('\u0000')
		.map((part) => part.trim())
	return (
		<span className="inline-flex flex-wrap items-baseline gap-x-[0.3em]">
			{before && <bdi>{before}</bdi>}
			{children}
			{after && <bdi>{after}</bdi>}
		</span>
	)
}

function Details({ model, locale }: { model: Model; locale: string }) {
	return (
		<Popover>
			<PopoverTrigger
				aria-label={`${m.modelsDetails()}: ${model.name}`}
				className="inline-flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-none border border-transparent text-muted-ink transition-colors hover:border-line hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none data-[state=open]:border-line data-[state=open]:bg-metal data-[state=open]:text-ink">
				<Info aria-hidden className="size-3.5" />
			</PopoverTrigger>
			<PopoverContent
				align="end"
				collisionPadding={16}
				className="w-auto min-w-52 max-w-[min(20rem,calc(100vw-2rem))] rounded-none border-line bg-paper p-4 text-[13px] leading-6 text-ink shadow-hard">
				<p className="text-ink">
					<Credit model={model} />
				</p>
				<dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 text-muted-ink">
					<dt>{m.modelsLicense()}</dt>
					<dd className="text-end text-ink">
						<bdi dir="ltr">{model.license}</bdi>
					</dd>
					<dt>{m.modelsSize()}</dt>
					<dd className="text-end text-ink">
						<bdi className="whitespace-nowrap">{formatSize(model.size, locale)}</bdi>
					</dd>
				</dl>
				{model.minAppVersion && (
					<p className="mt-2 border-t border-line pt-2 text-muted-ink">
						<NeedsVersion version={model.minAppVersion} />
					</p>
				)}
			</PopoverContent>
		</Popover>
	)
}

function Credit({ model }: { model: Model }) {
	return (
		<Slotted pattern={(publisher) => m.modelsBy({ publisher })}>
			<a
				href={model.publisher.url}
				target="_blank"
				rel="noreferrer"
				dir="ltr"
				className="rounded-none text-ink underline decoration-line underline-offset-4 transition-colors hover:decoration-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
				{model.publisher.name}
			</a>
		</Slotted>
	)
}

function NeedsVersion({ version }: { version: string }) {
	return (
		<Slotted pattern={(slot) => m.modelsNeedsVersion({ version: slot })}>
			<bdi dir="ltr">{version}</bdi>
		</Slotted>
	)
}

function Card({ model, top, locale }: { model: Model; top: boolean; locale: string }) {
	const description = describe(model, locale)
	const titleId = `model-${model.id}`

	return (
		<li
			aria-labelledby={titleId}
			className={cn(
				'relative flex flex-col rounded-none border bg-paper p-5 text-ink shadow-hard-sm transition-[box-shadow,border-color] duration-150 hover:shadow-hard',
				top ? 'border-ink bg-metal shadow-hard-accent' : 'border-line hover:border-ink',
			)}>
			{/* Sits on the card's edge, so the titles of a row stay on one line with or without it. */}
			{top && (
				<span className="absolute start-5 top-0 -translate-y-1/2 rounded-none border border-ink bg-signal px-2.5 py-0.5 font-mono text-[10px] font-medium leading-4 tracking-[0.08em] text-on-signal uppercase shadow-hard-sm">
					{m.modelsTagRecommended()}
				</span>
			)}
			<div className="flex items-start justify-between gap-2">
				{/* Names are Latin: laid out left to right, but still hugging the card's reading edge. */}
				<h3 id={titleId} className="min-w-0 text-start text-[17px] font-semibold leading-6 tracking-[-0.02em] text-ink">
					<bdi dir="ltr">{model.name}</bdi>
				</h3>
				<Details model={model} locale={locale} />
			</div>
			{/* Direction follows the language of the text shown, alignment follows the card. */}
			<p
				lang={description.locale}
				dir={getTextDirection(description.locale as Locale)}
				className="model-description mt-1.5 text-[14px] leading-6 text-muted-ink">
				{description.text}
			</p>
			<ul className="model-meta mt-3 flex flex-wrap items-baseline gap-x-4 overflow-x-clip text-[13px] leading-6 text-muted-ink">
				<li>
					<Credit model={model} />
				</li>
				<li>
					<bdi className="whitespace-nowrap tabular-nums">{formatSize(model.size, locale)}</bdi>
				</li>
			</ul>
			{needsNewerApp(model, latestVersion) && (
				<p className="text-[13px] leading-6 text-muted-ink">
					<NeedsVersion version={model.minAppVersion!} />
				</p>
			)}
			<div className="mt-auto pt-4">
				<div className="flex flex-wrap items-center gap-2 border-t border-line pt-4">
					<a
						href={deepLink(model.url)}
						aria-label={`${m.modelsOpenInVibe()}: ${model.name}`}
						className={buttonVariants({ size: 'sm', variant: top ? 'default' : 'secondary', className: 'rounded-none shadow-hard-sm' })}>
						{m.modelsOpenInVibe()}
					</a>
					<CopyButton text={model.url} label={m.modelsCopyLink()} copiedLabel={m.modelsCopied()} ariaLabel={`${m.modelsCopyLink()}: ${model.name}`} />
				</div>
			</div>
		</li>
	)
}

function Group({ list, top, locale }: { list: Model[]; top: Model | undefined; locale: string }) {
	return (
		<ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
			{list.map((model) => (
				<Card key={model.id} model={model} top={model === top} locale={locale} />
			))}
		</ul>
	)
}

export default function Models() {
	const locale = getLocale()
	const [params, setParams] = useSearchParams()
	const language = languageFromParam(params.get('lang')) ?? defaultLanguage(locale)
	const { top, first, rest, divider } = useMemo(() => modelsFor(language), [language])

	useEffect(() => {
		document.title = `Vibe ${m.models()}`
		return () => {
			document.title = 'Vibe'
		}
	}, [locale])

	function choose(code: string) {
		const next = new URLSearchParams(params)
		next.set('lang', code)
		setParams(next, { replace: true, preventScrollReset: true })
	}

	return (
		<main className="site-container pt-14 pb-24 lg:pt-20" dir={getTextDirection(locale)}>
			<header className="flex flex-col gap-8 border-b border-line pb-10 sm:flex-row sm:items-end sm:justify-between">
				<div>
					<p className="eyebrow text-ink">01 / {m.models()}</p>
					<h1 className="mt-4 max-w-[18ch] text-[clamp(2.75rem,7vw,4.5rem)] leading-[0.95] font-bold tracking-[-0.05em] text-ink text-balance">
						{m.modelsTitle()}
					</h1>
					<p className="mt-4 max-w-[46ch] text-[15px] leading-7 text-muted-ink">{m.modelsLead()}</p>
				</div>
				<LanguagePicker value={language} onSelect={choose} locale={locale} />
			</header>

			<div className="mt-10" aria-live="polite">
				<Group list={first} top={top} locale={locale} />
				{rest.length > 0 && (
					<>
						<h2 className="eyebrow mt-12 mb-5 flex items-center gap-4 text-ink after:h-px after:flex-1 after:bg-line after:content-['']">
							02 / {divider === 'every' ? m.modelsEveryLanguage() : m.modelsSpecificLanguages()}
						</h2>
						<Group list={rest} top={top} locale={locale} />
					</>
				)}
			</div>

			<p className="mt-10 max-w-[68ch] rounded-none border border-line bg-metal p-4 text-[13px] leading-6 text-muted-ink shadow-hard-sm">
				{m.modelsNoApp()}{' '}
				<Link
					to="/"
					className="rounded-none text-ink underline decoration-line underline-offset-4 transition-colors hover:decoration-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
					{m.download()}
				</Link>
			</p>
		</main>
	)
}
