// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { findWindowsArm64Asset } from './release'

const x64 = {
	url: 'https://github.com/christian98b/vibe/releases/download/v3.5.0/vibe_3.5.0_x64-setup.exe',
	name: 'vibe_3.5.0_x64-setup.exe',
	platform: 'Windows',
	arch: 'windows-x86_64',
}

const arm64 = {
	url: 'https://github.com/christian98b/vibe/releases/download/v3.5.0/vibe_3.5.0_arm64-setup.exe',
	name: 'vibe_3.5.0_arm64-setup.exe',
	platform: 'Windows',
	arch: 'windows-aarch64',
}

describe('findWindowsArm64Asset', () => {
	it('returns undefined instead of inventing a URL when ARM64 is absent', () => {
		expect(findWindowsArm64Asset([x64])).toBeUndefined()
	})

	it('returns the published ARM64 asset unchanged', () => {
		expect(findWindowsArm64Asset([x64, arm64])).toBe(arm64)
	})
})
