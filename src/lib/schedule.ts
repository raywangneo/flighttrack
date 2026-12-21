// Weekday convention shared with the backend — keep in sync with
// backend/app/schedule.py and backend/app/predict.py:
//
//   days_mask bit0 = Monday ... bit6 = Sunday  (i.e. bit index = ISO weekday - 1)
//
// JavaScript's Date.getDay() is different: 0 = Sunday ... 6 = Saturday. Using
// getDay() directly as a bit index would be silently wrong (right Mon-Sat
// shifted by one, and Sunday landing on bit 0 = Monday), so always go through
// isoWeekday() below.

export const MAX_DAYS_AHEAD = 330;

const DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const MS_PER_DAY = 24 * 60 * 60 * 1000;

/** ISO weekday: 1 = Monday ... 7 = Sunday. */
export function isoWeekday(date: Date): number {
  const d = date.getDay();
  return d === 0 ? 7 : d;
}

/** Does a flight with this days_mask historically operate on this date's weekday? */
export function operatesOn(daysMask: number, date: Date): boolean {
  return ((daysMask >> (isoWeekday(date) - 1)) & 1) === 1;
}

export function startOfDay(date: Date): Date {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

export function addDays(date: Date, days: number): Date {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);
}

export function isSameDay(a: Date, b: Date): boolean {
  return (
    a.getFullYear() === b.getFullYear() &&
    a.getMonth() === b.getMonth() &&
    a.getDate() === b.getDate()
  );
}

/** Whole calendar days from `from` to `to` (DST-safe: rounds the ms difference). */
export function daysBetween(from: Date, to: Date): number {
  return Math.round((startOfDay(to).getTime() - startOfDay(from).getTime()) / MS_PER_DAY);
}

/** A date the user may pick: today or later, within the horizon, on a day the flight operates. */
export function isSelectableDate(daysMask: number, date: Date, today: Date): boolean {
  const diff = daysBetween(today, date);
  return diff >= 0 && diff <= MAX_DAYS_AHEAD && operatesOn(daysMask, date);
}

/** 870 -> "2:30 PM" */
export function formatMinutes(minutes: number): string {
  const m = ((minutes % 1440) + 1440) % 1440;
  const h24 = Math.floor(m / 60);
  const min = m % 60;
  const suffix = h24 >= 12 ? 'PM' : 'AM';
  const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
  return `${h12}:${String(min).padStart(2, '0')} ${suffix}`;
}

/** 127 -> "Every day", 31 -> "Weekdays", 21 -> "Mon, Wed, Fri" */
export function describeDays(daysMask: number): string {
  if ((daysMask & 127) === 127) return 'Every day';
  if ((daysMask & 127) === 31) return 'Weekdays';
  if ((daysMask & 127) === 96) return 'Weekends';
  const names = DAY_NAMES.filter((_, i) => (daysMask >> i) & 1);
  return names.length ? names.join(', ') : 'No known days';
}

export function formatDate(date: Date): string {
  return date.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' });
}

/**
 * Build the backend's `scheduled_departure`: ISO8601 wall-clock time at the
 * ORIGIN airport with no UTC offset (deliberately not a JS Date -> toISOString,
 * which would shift it into UTC).
 */
export function toScheduledDeparture(date: Date, minutesSinceMidnight: number): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const m = ((minutesSinceMidnight % 1440) + 1440) % 1440;
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(Math.floor(m / 60))}:${pad(m % 60)}:00`
  );
}

/** Half-hour slots for the route search's "around what time?" picker. */
export function timeSlots(): { label: string; minutes: number }[] {
  return Array.from({ length: 48 }, (_, i) => ({
    minutes: i * 30,
    label: formatMinutes(i * 30),
  }));
}
