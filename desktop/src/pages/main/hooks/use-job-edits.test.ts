// @vitest-environment jsdom

import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job } from './queue-types'
import { useJobEdits } from './use-job-edits'

const store = vi.hoisted(() => ({
	notifyTranscriptsChanged: vi.fn(),
	renameTranscript: vi.fn(),
	updateTranscriptSegments: vi.fn(),
	updateTranscriptSpeakerNames: vi.fn(),
	updateTranscriptSummary: vi.fn(),
	updateTranscriptThread: vi.fn(),
}))

vi.mock('~/lib/transcripts-store', () => store)

/** The per-job chaining use-transcribe-queue provides: one operation per job at a time. */
function createSerializer() {
	const operations = new Map<string, Promise<unknown>>()
	return <T>(jobId: string, operation: () => Promise<T>): Promise<T> => {
		const previous = operations.get(jobId) ?? Promise.resolve()
		const current = previous.catch(() => undefined).then(operation)
		operations.set(jobId, current)
		void current.finally(() => {
			if (operations.get(jobId) === current) operations.delete(jobId)
		})
		return current
	}
}

const savedPath = '/projects/Meeting-20260826-102030/transcript.vibe.json'

function setup() {
	const job: Job = {
		id: 'job-1',
		name: 'Meeting',
		path: '/media/a.wav',
		status: 'done',
		progress: 100,
		segments: [{ start: 0, stop: 1, text: 'hello' }],
		savedPath,
	}
	const jobsRef = { current: [job] as Job[] }
	const commit = vi.fn((next: Job[]) => {
		jobsRef.current = next
	})
	const patch = vi.fn((id: string, changes: Partial<Job>) => {
		jobsRef.current = jobsRef.current.map((candidate) => (candidate.id === id ? { ...candidate, ...changes } : candidate))
	})
	const { result } = renderHook(() => useJobEdits({ jobsRef, commit, patch, serializeProjectOperation: createSerializer() }))
	return { result, jobsRef }
}

beforeEach(() => {
	store.updateTranscriptSegments.mockReset().mockResolvedValue(true)
	store.updateTranscriptSummary.mockReset().mockResolvedValue(true)
	store.updateTranscriptThread.mockReset().mockResolvedValue(true)
	store.updateTranscriptSpeakerNames.mockReset().mockResolvedValue(true)
})

describe('useJobEdits write-back', () => {
	it('serializes successive writes to the same job', async () => {
		const { result } = setup()
		const gates: (() => void)[] = []
		store.updateTranscriptSummary.mockImplementation(() => new Promise<boolean>((resolve) => gates.push(() => resolve(true))))

		result.current.setJobSummary('job-1', 'first')
		result.current.setJobSummary('job-1', 'second')

		// The second write must not reach the disk while the first is still in flight.
		await waitFor(() => expect(store.updateTranscriptSummary).toHaveBeenCalledTimes(1))
		gates[0]()
		await waitFor(() => expect(store.updateTranscriptSummary).toHaveBeenCalledTimes(2))
		expect(store.updateTranscriptSummary.mock.calls[1][1]).toBe('second')
		gates[1]()
	})

	it('re-reads the live project path inside the serializer, so a rename is never written to the old folder', async () => {
		const { result, jobsRef } = setup()
		const gates: (() => void)[] = []
		store.updateTranscriptSegments.mockImplementation(() => new Promise<boolean>((resolve) => gates.push(() => resolve(true))))

		result.current.setSegments('job-1', [{ start: 0, stop: 1, text: 'one' }])
		result.current.setSegments('job-1', [{ start: 0, stop: 1, text: 'two' }])
		await waitFor(() => expect(store.updateTranscriptSegments).toHaveBeenCalledTimes(1))
		expect(store.updateTranscriptSegments.mock.calls[0][0]).toBe(savedPath)

		// A rename finished while the first write was in flight: the project moved.
		const renamed = '/projects/Renamed-20260826-102030/transcript.vibe.json'
		jobsRef.current = jobsRef.current.map((job) => ({ ...job, savedPath: renamed }))
		gates[0]()
		await waitFor(() => expect(store.updateTranscriptSegments).toHaveBeenCalledTimes(2))
		expect(store.updateTranscriptSegments.mock.calls[1][0]).toBe(renamed)
		gates[1]()
	})

	it('does not write when the job has no saved project', async () => {
		const { result, jobsRef } = setup()
		jobsRef.current = jobsRef.current.map((job) => ({ ...job, savedPath: undefined }))

		result.current.setJobSummary('job-1', 'summary')
		result.current.setJobThread('job-1', [{ question: 'q', answer: 'a' }])
		result.current.setSpeakerName('job-1', 0, 'Ada')
		result.current.setSegments('job-1', [{ start: 0, stop: 1, text: 'edited' }])
		await new Promise((resolve) => setTimeout(resolve, 10))

		expect(store.updateTranscriptSummary).not.toHaveBeenCalled()
		expect(store.updateTranscriptThread).not.toHaveBeenCalled()
		expect(store.updateTranscriptSpeakerNames).not.toHaveBeenCalled()
		expect(store.updateTranscriptSegments).not.toHaveBeenCalled()
	})
})
