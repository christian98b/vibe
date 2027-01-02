'use client'

import * as React from 'react'
import * as TooltipPrimitive from '@radix-ui/react-tooltip'

import { cn } from '~/lib/style'

const TooltipProvider = TooltipPrimitive.Provider

const Tooltip = TooltipPrimitive.Root

const TooltipTrigger = React.forwardRef<React.ElementRef<typeof TooltipPrimitive.Trigger>, React.ComponentPropsWithoutRef<typeof TooltipPrimitive.Trigger>>(
	({ onFocus, ...props }, ref) => (
		<TooltipPrimitive.Trigger
			ref={ref}
			onFocus={(event) => {
				onFocus?.(event)
				// A dialog closed with the mouse hands focus back here; only keyboard focus asks for the hint.
				if (!event.currentTarget.matches(':focus-visible')) event.preventDefault()
			}}
			{...props}
		/>
	),
)
TooltipTrigger.displayName = TooltipPrimitive.Trigger.displayName

const TooltipContent = React.forwardRef<React.ElementRef<typeof TooltipPrimitive.Content>, React.ComponentPropsWithoutRef<typeof TooltipPrimitive.Content>>(
	({ className, sideOffset = 4, ...props }, ref) => (
		<TooltipPrimitive.Portal>
			<TooltipPrimitive.Content
				ref={ref}
				sideOffset={sideOffset}
				className={cn(
					'z-50 max-w-[220px] overflow-hidden whitespace-normal break-words rounded-none border border-border bg-primary px-3 py-2 text-sm leading-snug text-primary-foreground shadow-hard-sm data-[state=open]:animate-in-smooth data-[state=closed]:animate-out-smooth origin-[--radix-tooltip-content-transform-origin]',
					className,
				)}
				{...props}
			/>
		</TooltipPrimitive.Portal>
	),
)
TooltipContent.displayName = TooltipPrimitive.Content.displayName

export { Tooltip, TooltipTrigger, TooltipContent, TooltipProvider }
