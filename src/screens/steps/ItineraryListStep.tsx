import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import type { ItineraryCandidate } from '../../api/types';
import { BackLink, StepTitle } from '../../components/ui';
import { describeDays, formatMinutes } from '../../lib/schedule';

interface Props {
  itineraries: ItineraryCandidate[];
  /** Set for route searches; >1 means we had to widen beyond ±1 hour. */
  bandHours?: number;
  onBack: () => void;
  onSelect: (itinerary: ItineraryCandidate) => void;
}

export default function ItineraryListStep({ itineraries, bandHours, onBack, onSelect }: Props) {
  const widened = bandHours !== undefined && bandHours > 1;

  return (
    <View>
      <BackLink onPress={onBack} />
      <StepTitle
        title="Choose your flight"
        subtitle={
          widened
            ? `Nothing within an hour of that time, so we widened the search to ±${bandHours} hours.`
            : itineraries.length > 1
              ? 'Several matches — pick the one you mean.'
              : undefined
        }
      />

      {itineraries.map((it) => (
        <TouchableOpacity
          key={`${it.airline}${it.flight_number}-${it.dep_time_minutes}`}
          style={styles.row}
          onPress={() => onSelect(it)}
        >
          <View style={styles.rowTop}>
            <Text style={styles.flight}>
              {it.airline} {it.flight_number}
            </Text>
            <Text style={styles.route}>
              {it.origin} → {it.dest}
            </Text>
          </View>
          <Text style={styles.times}>
            {formatMinutes(it.dep_time_minutes)} → {formatMinutes(it.arr_time_minutes)}
          </Text>
          <Text style={styles.days}>{describeDays(it.days_mask)}</Text>
        </TouchableOpacity>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    borderWidth: 1,
    borderColor: '#d6d6d6',
    borderRadius: 12,
    padding: 14,
    marginBottom: 10,
    backgroundColor: '#fafafa',
  },
  rowTop: { flexDirection: 'row', justifyContent: 'space-between', marginBottom: 4 },
  flight: { fontSize: 18, fontWeight: '700' },
  route: { fontSize: 16, color: '#333' },
  times: { fontSize: 16, color: '#222' },
  days: { fontSize: 13, color: '#777', marginTop: 4 },
});
