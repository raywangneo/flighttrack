import type { BucketName } from '../api/types';

export interface BucketMeta {
  label: string; // short name shown on the badge
  range: string; // human-readable delay range
  color: string; // background color for badges/bars
  textColor: string; // readable text color on top of `color`
}

// Ordered mildest -> most severe; the order is also used to render the
// probability breakdown top to bottom.
export const BUCKET_ORDER: BucketName[] = [
  'on_time',
  'little_late',
  'late',
  'very_late',
  'mega_late',
];

export const BUCKETS: Record<BucketName, BucketMeta> = {
  on_time: { label: 'On time', range: 'Under 15 min', color: '#2e7d32', textColor: '#ffffff' },
  little_late: { label: 'A little late', range: '15–30 min', color: '#f9c80e', textColor: '#3a2f00' },
  late: { label: 'Late', range: '30–60 min', color: '#f57c00', textColor: '#ffffff' },
  very_late: { label: 'Very late', range: '1–2 hours', color: '#d32f2f', textColor: '#ffffff' },
  mega_late: { label: 'Mega late', range: 'Over 2 hours', color: '#6a0f1f', textColor: '#ffffff' },
};
