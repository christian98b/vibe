// @vitest-environment jsdom

import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '~/components/ui/tooltip'
import { m } from '~/paraglide/messages.js'
import { ModelsSection } from './models'
import type { SettingsViewModel } from './shared'

vi.mock('~/lib/gpu-memory', () => ({ forgetGpuMemory: vi.fn(), useRunsOnCpuHere: () => false }))
vi.mock('~/lib/model-install', () => ({
	useInstallCompleted: vi.fn(),
	useInstallState: () => ({ active: null }),
}))
vi.mock('~/lib/model', () => ({ getFriendlyModelName: (name: string) => name }))
vi.mock('~/lib/model-catalog', () => ({ catalogNameForFile: () => null }))
vi.mock('~/lib/model-catalog-source', () => ({ bundledCatalog: { models: [] } }))
vi.mock('~/components/brand-glyph', () => ({ ModelGlyph: () => null }))

const gpuDevice = { index: 0, name: 'GPUOpenCL', description: 'Qualcomm(R) Adreno(TM) X1-85 GPU', type: 'gpu' }

afterEach(() => cleanup())

function mount({
	isWindowsArm64,
	engine = 'whisper',
	isMacOS = false,
	gpuDevices = [gpuDevice],
	gpuDevicesLoaded = true,
}: {
	isWindowsArm64: boolean
	engine?: string | null
	isMacOS?: boolean
	gpuDevices?: SettingsViewModel['gpuDevices']
	gpuDevicesLoaded?: boolean
}) {
	const vm = {
		models: [],
		corruptModels: [],
		gpuDevices,
		gpuDevicesLoaded,
		isMacOS,
		isWindowsArm64,
		preference: {
			modelPath: null,
			modelMetadata: engine === null ? null : { capabilities: { engine } },
			modelDisplayNames: {},
			noGpu: false,
			gpuDevice: null,
			setModelDisplayNames: vi.fn(),
			setNoGpu: vi.fn(),
			setGpuDevice: vi.fn(),
		},
		loadModels: vi.fn(),
		selectModel: vi.fn(),
		downloadURL: '',
		setDownloadURL: vi.fn(),
		downloadModel: vi.fn(),
		openModelsUrl: vi.fn(),
		openModelPath: vi.fn(),
		changeModelsFolder: vi.fn(),
	} as unknown as SettingsViewModel

	render(
		<TooltipProvider>
			<ModelsSection vm={vm} onOpenCatalog={vi.fn()} />
		</TooltipProvider>,
	)
	return (screen.queryByText(m.settingsHardware())?.closest('section') ?? null) as HTMLElement | null
}

function expectHardwareControls(group: HTMLElement | null) {
	if (!group) throw new Error('Expected the hardware settings group')
	expect(within(group).getByRole('switch', { name: m.transcribeOnCpu() })).toBeTruthy()
	expect(within(group).getByRole('combobox')).toBeTruthy()
}

describe('Windows on ARM64 hardware settings', () => {
	it('shows the CPU switch and GPU device selector for Cohere', () => {
		expectHardwareControls(mount({ isWindowsArm64: true, engine: 'cohere' }))
	})

	it('hides the hardware group for other engines', () => {
		expect(mount({ isWindowsArm64: true, engine: 'whisper' })).toBeNull()
		expect(screen.queryByRole('switch', { name: m.transcribeOnCpu() })).toBeNull()
	})

	it('hides the hardware group when model metadata is unavailable', () => {
		expect(mount({ isWindowsArm64: true, engine: null })).toBeNull()
	})
})

describe('hardware settings on other platforms', () => {
	it('keeps the existing controls for non-Cohere engines', () => {
		expectHardwareControls(mount({ isWindowsArm64: false, engine: 'whisper' }))
	})

	it('keeps the Intel macOS empty-device special case', () => {
		expect(mount({ isWindowsArm64: false, engine: 'cohere', isMacOS: true, gpuDevices: [] })).toBeNull()
	})

	it('keeps the GPU device selector hidden on macOS when devices exist', () => {
		const group = mount({ isWindowsArm64: false, engine: 'whisper', isMacOS: true })
		expect(group).not.toBeNull()
		expect(within(group as HTMLElement).getByRole('switch', { name: m.transcribeOnCpu() })).toBeTruthy()
		expect(within(group as HTMLElement).queryByRole('combobox')).toBeNull()
		expect(within(group as HTMLElement).queryByRole('spinbutton', { name: m.gpuDevice() })).toBeNull()
	})
})
