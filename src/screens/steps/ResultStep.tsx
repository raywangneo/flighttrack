import { StyleSheet, Text, View } from 'react-native';
import type { ItineraryCandidate, LiveInfo, PredictResponse } from '../../api/types';
import { BackLink, PrimaryButton } from '../../components/ui';
import { BUCKET_ORDER, BUCKETS } from '../../lib/buckets';
import { formatDate, formatMinutes } from '../../lib/schedule';

interface Props {
  itinerary: ItineraryCandidate;
  date: Date;
  result: PredictResponse;
  onBack: () => void;
  onStartOver: () => void;
}

// never "100%" or "0%": no forecast is that sure, and a posted time can move
const pct = (p: number) => (p > 0.99 ? '>99%' : p < 0.01 ? '<1%' : `${Math.round(p * 100)}%`);

// Compare this flight's late-risk with the typical flight so the number has context.
function riskVsTypical(late: number, typical: number): { text: string; color: string } {
  if (late >= typical * 1.25) return { text: 'Higher than a typical flight', color: '#c62828' };
  if (late <= typical * 0.8) return { text: 'Lower than a typical flight', color: '#2e7d32' };
  return { text: 'About the same as a typical flight', color: '#555' };
}

function timing(minutes: number): string {
  if (Math.abs(minutes) < 5) return 'on time';
  return minutes > 0 ? `${minutes} min late` : `${-minutes} min early`;
}

function inboundText({ inbound }: LiveInfo): string {
  if (!inbound) return 'No earlier flight of your plane today is known.';
  const what = `Your plane${inbound.flight ? ` (${inbound.flight} from ${inbound.origin})` : ` from ${inbound.origin}`}`;
  const delay = inbound.delay_minutes;
  if (inbound.status === 'landed') return `${what} has landed${delay === null ? '' : `, ${timing(delay)}`}.`;
  if (inbound.status === 'in_air') return `${what} is in the air${delay === null ? '' : `, expected ${timing(delay)}`}.`;
  return `${what} has not left yet${delay === null ? '' : `, expected ${timing(delay)}`}.`;
}

export default function ResultStep({ itinerary, date, result, onBack, onStartOver }: Props) {
  const top = BUCKETS[result.predicted_bucket];
  const risk = riskVsTypical(result.late_probability, result.typical_late_probability);

  return (
    <View>
      <BackLink onPress={onBack} />

      <Text style={styles.flight}>
        {itinerary.airline} {itinerary.flight_number} · {itinerary.origin} → {itinerary.dest}
      </Text>
      <Text style={styles.when}>
        {formatDate(date)} · departs {formatMinutes(itinerary.dep_time_minutes)}
      </Text>

      <View style={[styles.hero, { backgroundColor: top.color }]}>
        <Text style={[styles.heroKicker, { color: top.textColor }]}>Most likely arrival</Text>
        <Text style={[styles.heroLabel, { color: top.textColor }]}>{top.label}</Text>
        <Text style={[styles.heroRange, { color: top.textColor }]}>
          {top.range} · {pct(result.bucket_probability)} chance
        </Text>
      </View>

      <View style={styles.riskBox}>
        <Text style={styles.riskLabel}>Chance of arriving 15+ minutes late</Text>
        <Text style={styles.riskValue}>{pct(result.late_probability)}</Text>
        <Text style={[styles.riskCompare, { color: risk.color }]}>
          {risk.text} ({pct(result.typical_late_probability)})
        </Text>
      </View>

      {result.live && (
        <View style={styles.liveBox}>
          <Text style={styles.liveTitle}>● Live</Text>
          {result.live.inbound_checked && <Text style={styles.liveText}>{inboundText(result.live)}</Text>}
          {(result.live.departure_delay_minutes ?? 0) >= 10 && (
            <Text style={styles.livePosted}>
              {result.live.departed ? 'Your flight left the gate' : 'Your departure is currently expected'}{' '}
              {result.live.departure_delay_minutes} min late. The risk shown takes this into account.
            </Text>
          )}
          <Text style={styles.liveSource}>
            Without live data the risk would read {pct(result.live.late_probability_without_live)}. Flight status
            from FlightAware.
          </Text>
        </View>
      )}

      <Text style={styles.sectionTitle}>How the risk is spread</Text>
      {BUCKET_ORDER.map((name) => {
        const meta = BUCKETS[name];
        const p = result.bucket_probabilities[name];
        const isTop = name === result.predicted_bucket;
        return (
          <View key={name} style={styles.barRow}>
            <View style={styles.barLabelCol}>
              <Text style={[styles.barLabel, isTop && styles.barLabelTop]}>{meta.label}</Text>
              <Text style={styles.barRange}>{meta.range}</Text>
            </View>
            <View style={styles.barTrack}>
              <View
                style={[styles.barFill, { width: `${Math.max(p * 100, 1)}%`, backgroundColor: meta.color }]}
              />
            </View>
            <Text style={styles.barPct}>{pct(p)}</Text>
          </View>
        );
      })}

      {result.caveats.map((c) => (
        <Text key={c} style={styles.caveat}>
          ⚠ {c}
        </Text>
      ))}
      <Text style={styles.footnote}>
        Based on schedule, weather and past performance, and calibrated against thousands of past
        flights. Most flights arrive on time, so &quot;On time&quot; is usually the single most likely
        outcome — the bars show how the remaining risk is spread across the delay levels.
      </Text>

      <PrimaryButton label="Check another flight" onPress={onStartOver} />
    </View>
  );
}

const styles = StyleSheet.create({
  flight: { fontSize: 20, fontWeight: '700' },
  when: { fontSize: 15, color: '#555', marginTop: 2, marginBottom: 16 },
  hero: { borderRadius: 16, padding: 20, marginBottom: 14 },
  riskBox: {
    borderWidth: 1,
    borderColor: '#e0e0e0',
    borderRadius: 12,
    padding: 14,
    marginBottom: 22,
    backgroundColor: '#fafafa',
  },
  liveBox: {
    borderWidth: 1,
    borderColor: '#b9d3f0',
    backgroundColor: '#eef5fd',
    borderRadius: 12,
    padding: 14,
    marginTop: -8,
    marginBottom: 22,
  },
  liveTitle: { fontSize: 13, fontWeight: '800', color: '#1565c0' },
  liveText: { fontSize: 15, color: '#222', marginTop: 4 },
  livePosted: { fontSize: 15, fontWeight: '700', color: '#c62828', marginTop: 6 },
  liveSource: { fontSize: 12, color: '#667', marginTop: 8 },
  riskLabel: { fontSize: 13, color: '#666' },
  riskValue: { fontSize: 30, fontWeight: '800', marginTop: 2 },
  riskCompare: { fontSize: 14, fontWeight: '600', marginTop: 2 },
  heroKicker: { fontSize: 13, opacity: 0.85, fontWeight: '600' },
  heroLabel: { fontSize: 34, fontWeight: '800', marginTop: 2 },
  heroRange: { fontSize: 16, marginTop: 4, fontWeight: '600' },
  sectionTitle: { fontSize: 15, fontWeight: '700', marginBottom: 10 },
  barRow: { flexDirection: 'row', alignItems: 'center', marginBottom: 10, gap: 10 },
  barLabelCol: { width: 104 },
  barLabel: { fontSize: 14, color: '#333' },
  barLabelTop: { fontWeight: '800' },
  barRange: { fontSize: 11, color: '#888' },
  barTrack: { flex: 1, height: 14, borderRadius: 7, backgroundColor: '#eee', overflow: 'hidden' },
  barFill: { height: '100%', borderRadius: 7 },
  barPct: { width: 40, textAlign: 'right', fontSize: 13, color: '#333' },
  caveat: { fontSize: 13, color: '#7a5c00', marginTop: 10 },
  footnote: { fontSize: 12, color: '#888', marginTop: 14, lineHeight: 17 },
});
