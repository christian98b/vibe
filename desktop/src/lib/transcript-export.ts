import type { TextFormat } from '~/components/format-select'
import { formatTimestamp, speakerName, unknownSpeaker, type Segment, type SpeakerNames } from '~/lib/transcript'
import { linesForExport, type LinesMode } from '~/lib/transcript-grouping'

export type TranscriptExportContent = 'transcript' | 'summary' | 'both'

export interface TranscriptExportOptions {
	content: TranscriptExportContent
	showTimestamps: boolean
	showSpeakers: boolean
	speakerLabel: string
	/** Names the user gave the speakers; unnamed ones fall back to "<speakerLabel> N". */
	speakerNames?: SpeakerNames
	title: string
	direction: 'rtl' | 'ltr'
	theme?: 'dark' | 'light'
}

/** Formats written to be read; the rest are subtitles or data and keep the engine's own lines. */
const READABLE_FORMATS: TextFormat[] = ['normal', 'md', 'html', 'docx', 'pdf']

/** The lines a format is written from: a readable one follows the transcript's Lines view. */
export function segmentsForFormat(format: TextFormat, segments: Segment[], lines: LinesMode): Segment[] {
	return READABLE_FORMATS.includes(format) ? linesForExport(segments, lines) : segments
}

export function includesTranscript(content: TranscriptExportContent) {
	return content !== 'summary'
}

export function includesSummary(content: TranscriptExportContent) {
	return content !== 'transcript'
}

function timestamp(start: number, stop: number, decimalMarker = '.', alwaysIncludeHours = false) {
	return `${formatTimestamp(start, alwaysIncludeHours, decimalMarker)} --> ${formatTimestamp(stop, alwaysIncludeHours, decimalMarker)}`
}

function speaker(segment: Segment, options: TranscriptExportOptions) {
	return options.showSpeakers && segment.speaker != null ? speakerName(segment.speaker, options.speakerLabel, options.speakerNames) : ''
}

/** The name a user chose for a speaker, when they chose one — machine formats carry it beside the index. */
function chosenSpeakerName(segment: Segment, options: TranscriptExportOptions) {
	const name = segment.speaker != null ? options.speakerNames?.[segment.speaker]?.trim() : undefined
	return name || undefined
}

export function segmentMetadata(segment: Segment, options: TranscriptExportOptions, previous?: Segment) {
	const time = options.showTimestamps ? timestamp(segment.start, segment.stop) : ''
	const directionalTime = time && options.direction === 'rtl' ? `\u2066${time}\u2069` : time
	let name = speaker(segment, options)
	if (previous && (previous.speaker ?? null) === (segment.speaker ?? null)) name = ''
	else if (options.showSpeakers && previous?.speaker != null && segment.speaker == null) name = unknownSpeaker(options.speakerLabel)
	return [directionalTime, name].filter(Boolean).join(' · ')
}

function sectioned(transcript: string, summary: string, options: TranscriptExportOptions, heading: (value: string) => string) {
	if (options.content === 'transcript') return transcript
	if (options.content === 'summary') return summary
	return `${heading('Transcript')}\n\n${transcript}\n\n${heading('Summary')}\n\n${summary}`
}

/** With `speakerOnChange`, lines that follow one by the same speaker do not repeat the name. */
function serializeText(segments: Segment[], summary: string, options: TranscriptExportOptions, speakerOnChange = false) {
	const transcript = segments
		.map((segment, index) => {
			const metadata = segmentMetadata(segment, options, speakerOnChange ? segments[index - 1] : undefined)
			return `${metadata ? `${metadata}\n` : ''}${segment.text.trim()}`
		})
		.join('\n\n')
	return sectioned(transcript, summary, options, (heading) => heading)
}

function serializeMarkdown(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const transcript = segments
		.map((segment) => {
			const metadata = segmentMetadata(segment, options)
			return `${metadata ? `**${metadata}**\n\n` : ''}${segment.text.trim()}`
		})
		.join('\n\n')
	const content = sectioned(transcript, summary, options, (heading) => `## ${heading}`)
	return options.title.trim() ? `# ${options.title.trim()}\n\n${content}` : content
}

/** Text for a subtitle file, where a blank line ends the block and "-->" marks its timing. */
function subtitleBlock(text: string) {
	return text
		.split(/\r\n|\r|\n/)
		.filter((line) => line.trim())
		.join('\n')
		.trim()
		.replace(/-->/g, '->')
}

function subtitleText(segment: Segment, options: TranscriptExportOptions) {
	const prefix = speaker(segment, options)
	return `${prefix ? `[${prefix}] ` : ''}${subtitleBlock(segment.text)}`
}

function serializeSrt(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const cues = includesTranscript(options.content)
		? segments.map((segment, index) => `${index + 1}\n${timestamp(segment.start, segment.stop, ',', true)}\n${subtitleText(segment, options)}`).join('\n\n')
		: ''
	const summaryBlock = includesSummary(options.content) ? `NOTE Summary\n${subtitleBlock(summary)}` : ''
	return [cues, summaryBlock].filter(Boolean).join('\n\n')
}

/** WebVTT reads "<" as a tag and "&" as an entity, so a player would drop that text; "-->" ends the cue. */
function escapeVtt(value: string) {
	return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/-->/g, '--&gt;')
}

function serializeVtt(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const cues = includesTranscript(options.content)
		? segments.map((segment) => `${timestamp(segment.start, segment.stop)}\n${escapeVtt(subtitleText(segment, options))}`).join('\n\n')
		: ''
	const summaryBlock = includesSummary(options.content) ? `NOTE Summary\n${subtitleBlock(summary)}` : ''
	return `WEBVTT\n\n${[cues, summaryBlock].filter(Boolean).join('\n\n')}`
}

function escapeHtml(value: string) {
	return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;')
}

function htmlText(value: string) {
	return escapeHtml(value).replace(/\r?\n/g, '<br>')
}

function serializeHtml(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const dark = options.theme === 'dark'
	const palette = dark
		? { paper: '#191919', ink: '#F3F2EE', metal: '#2B2B2B', line: '#44443F', signal: '#FF5A36', onSignal: '#191919', mutedInk: '#B5B5AC' }
		: { paper: '#F3F2EE', ink: '#191919', metal: '#D9D9D3', line: '#C8C8C0', signal: '#FF5A36', onSignal: '#191919', mutedInk: '#5F5F59' }
	const transcript = segments
		.map((segment) => {
			const metadata = segmentMetadata(segment, options)
			return `<article class="segment">${metadata ? `<div class="metadata">${escapeHtml(metadata)}</div>` : ''}<p>${htmlText(segment.text.trim())}</p></article>`
		})
		.join('\n')
	const sections: string[] = []
	if (includesTranscript(options.content)) {
		sections.push(`<section class="transcript">${options.content === 'both' ? '<h2>Transcript</h2>' : ''}${transcript}</section>`)
	}
	if (includesSummary(options.content)) {
		sections.push(`<section class="summary">${options.content === 'both' ? '<h2>Summary</h2>' : ''}<p>${htmlText(summary)}</p></section>`)
	}
	const title = options.title.trim()
	return [
		'<!doctype html>',
		`<html dir="${options.direction}">`,
		'<head>',
		'<meta charset="utf-8">',
		`<meta name="color-scheme" content="${dark ? 'dark' : 'light'}">`,
		`<title>${escapeHtml(title)}</title>`,
		`<style>:root{color-scheme:${dark ? 'dark' : 'light'}}*{box-sizing:border-box}html,body{min-height:100%;margin:0;background:${palette.metal};color:${palette.ink}}body{padding:24px}::selection{background:${palette.signal};color:${palette.onSignal}}.html{min-height:calc(100vh - 48px);max-width:1000px;margin:0 auto;padding:48px;border:1px solid ${palette.line};background:${palette.paper};color:${palette.ink};font-family:Arial,Helvetica,sans-serif;font-size:16px;line-height:1.6}.html h1{margin:0 0 32px;padding:0 0 16px;border-bottom:4px solid ${palette.signal};color:${palette.ink};font-size:clamp(32px,6vw,56px);font-weight:700;letter-spacing:-.045em;line-height:1.05;text-align:start}.html h2{margin:32px 0 16px;padding:0 0 8px;border-bottom:1px solid ${palette.line};color:${palette.ink};font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:11px;font-weight:700;letter-spacing:.1em;line-height:1.4;text-transform:uppercase}.html .segment{margin:0;padding:20px 0;border-bottom:1px solid ${palette.line}}.html .metadata{margin:0 0 6px;color:${palette.mutedInk};font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:10px;font-weight:600;letter-spacing:.1em;line-height:1.4;text-transform:uppercase}.html .segment p,.html .summary p{margin:0;white-space:normal}.html .summary{padding:20px;border:1px solid ${palette.line};background:${palette.metal}}@media screen{.html{box-shadow:6px 6px 0 ${palette.signal}}}@media print{@page{margin:16mm}html,body{background:#fff;color:#191919}body{padding:0}.html{min-height:0;max-width:none;margin:0;padding:0;border:0;box-shadow:none;background:#fff;color:#191919}.html h1,.html h2{color:#191919}.html .metadata{color:#5F5F59}.html .segment,.html .summary{border-color:#C8C8C0}.html .summary{background:transparent}.html h1,.html h2,.html .metadata{break-after:avoid}}</style>`,
		'</head>',
		'<body>',
		`<main class="html printable" dir="${options.direction}">`,
		title ? `<h1>${escapeHtml(title)}</h1>` : '',
		...sections,
		'</main>',
		'</body>',
		'</html>',
	]
		.filter(Boolean)
		.join('\n')
}

function serializeJson(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const output: { title?: string; direction: 'rtl' | 'ltr'; transcript?: object[]; summary?: string } = {
		direction: options.direction,
	}
	if (options.title.trim()) output.title = options.title.trim()
	if (includesTranscript(options.content)) {
		output.transcript = segments.map((segment) => {
			const row: { start?: number; stop?: number; speaker?: number; speakerName?: string; text: string } = { text: segment.text.trim() }
			if (options.showTimestamps) {
				row.start = segment.start / 100
				row.stop = segment.stop / 100
			}
			if (options.showSpeakers && segment.speaker != null) {
				row.speaker = segment.speaker + 1
				const name = chosenSpeakerName(segment, options)
				if (name) row.speakerName = name
			}
			return row
		})
	}
	if (includesSummary(options.content)) output.summary = summary
	return JSON.stringify(output, null, 2)
}

function escapeCsv(value: string | number) {
	return `"${String(value).replace(/"/g, '""')}"`
}

function serializeCsv(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const header = ['content', ...(options.showTimestamps ? ['start', 'end'] : []), ...(options.showSpeakers ? ['speaker'] : []), 'text']
	const rows: Array<Array<string | number>> = []
	if (includesTranscript(options.content)) {
		for (const segment of segments) {
			rows.push([
				'transcript',
				...(options.showTimestamps ? [formatTimestamp(segment.start, true, '.'), formatTimestamp(segment.stop, true, '.')] : []),
				...(options.showSpeakers ? [segment.speaker != null ? (chosenSpeakerName(segment, options) ?? segment.speaker + 1) : ''] : []),
				segment.text.trim(),
			])
		}
	}
	if (includesSummary(options.content)) {
		rows.push(['summary', ...(options.showTimestamps ? ['', ''] : []), ...(options.showSpeakers ? [''] : []), summary])
	}
	return [header.join(','), ...rows.map((row) => row.map(escapeCsv).join(','))].join('\n')
}

function serializeDocumentPreview(segments: Segment[], summary: string, options: TranscriptExportOptions) {
	const content = serializeText(segments, summary, options)
	return [options.title.trim(), content].filter(Boolean).join('\n\n')
}

export function serializeTranscriptExport(format: TextFormat, segments: Segment[], summary: string | undefined, options: TranscriptExportOptions): string {
	const normalizedSummary = summary?.trim() ?? ''
	switch (format) {
		case 'md':
			return serializeMarkdown(segments, normalizedSummary, options)
		case 'srt':
			return serializeSrt(segments, normalizedSummary, options)
		case 'vtt':
			return serializeVtt(segments, normalizedSummary, options)
		case 'html':
			return serializeHtml(segments, normalizedSummary, options)
		case 'json':
			return serializeJson(segments, normalizedSummary, options)
		case 'csv':
			return serializeCsv(segments, normalizedSummary, options)
		case 'docx':
		case 'pdf':
			return serializeDocumentPreview(segments, normalizedSummary, options)
		case 'normal':
			return serializeText(segments, normalizedSummary, options, true)
	}
}
