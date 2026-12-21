import Constants from 'expo-constants';
import type {
  FlightNumberSearchResponse,
  PredictRequest,
  PredictResponse,
  RouteSearchResponse,
} from './types';

// EXPO_PUBLIC_API_BASE_URL (e.g. from a gitignored .env.local) lets local
// development point at a local backend without touching app.json, which
// holds the production URL.
const API_BASE_URL: string =
  process.env.EXPO_PUBLIC_API_BASE_URL ??
  (Constants.expoConfig?.extra?.apiBaseUrl as string | undefined) ??
  'http://localhost:8000';

// Render's free tier sleeps after 15 min idle; first request after that can
// take 30-60s to cold-start, so this timeout is deliberately generous.
const REQUEST_TIMEOUT_MS = 45000;

async function fetchWithTimeout(url: string, options: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeoutId);
  }
}

async function getJson<T>(path: string, what: string): Promise<T> {
  const res = await fetchWithTimeout(`${API_BASE_URL}${path}`, { method: 'GET' });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`${what} failed (${res.status})${body ? `: ${body}` : ''}`);
  }
  return res.json();
}

export function getAirports(): Promise<string[]> {
  return getJson<string[]>('/airports', 'Loading airports');
}

export function searchByFlightNumber(query: string): Promise<FlightNumberSearchResponse> {
  return getJson<FlightNumberSearchResponse>(
    `/schedule/by-flight-number?query=${encodeURIComponent(query)}`,
    'Flight search',
  );
}

export function searchByRoute(
  origin: string,
  dest: string,
  timeOfDayMinutes: number,
): Promise<RouteSearchResponse> {
  const params = new URLSearchParams({
    origin,
    dest,
    time_of_day_minutes: String(timeOfDayMinutes),
  });
  return getJson<RouteSearchResponse>(`/schedule/by-route?${params.toString()}`, 'Route search');
}

export async function predictDelay(req: PredictRequest): Promise<PredictResponse> {
  const res = await fetchWithTimeout(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`Prediction failed (${res.status}): ${body}`);
  }
  return res.json();
}
