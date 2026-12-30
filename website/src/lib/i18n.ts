import localeRegistry from '../../../i18n/locales.json'

export const supportedWebsiteLocales = localeRegistry.filter((locale) => locale.website).map(({ code }) => code)
