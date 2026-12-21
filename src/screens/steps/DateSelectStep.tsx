import { useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import type { ItineraryCandidate } from '../../api/types';
import CalendarGrid from '../../components/CalendarGrid';
import { BackLink, ErrorText, PrimaryButton, StepTitle } from '../../components/ui';
import {
  addDays,
  describeDays,
  formatDate,
  formatMinutes,
  isSameDay,
  isSelectableDate,
  startOfDay,
} from '../../lib/schedule';

interface Props {
  itinerary: ItineraryCandidate;
  submitting: boolean;
  error: string | null;
  onBack: () => void;
  onPredict: (date: Date) => void;
}

export default function DateSelectStep({ itinerary, submitting, error, onBack, onPredict }: Props) {
  const [today] = useState(() => startOfDay(new Date()));
  const tomorrow = addDays(today, 1);

  const mask = itinerary.days_mask;
  const todayOk = isSelectableDate(mask, today, today);
  const tomorrowOk = isSelectableDate(mask, tomorrow, today);

  // Default to today when the flight operates today; otherwise leave it for
  // the user to choose (the calendar already greys out the invalid days).
  const [selected, setSelected] = useState<Date | null>(todayOk ? today : null);

  return (
    <View>
      <BackLink onPress={onBack} />
      <StepTitle
        title="Which day?"
        subtitle={`${itinerary.airline} ${itinerary.flight_number} · ${itinerary.origin} → ${itinerary.dest} · departs ${formatMinutes(itinerary.dep_time_minutes)}`}
      />

      <Text style={styles.operates}>Usually operates: {describeDays(mask)}</Text>

      {todayOk || tomorrowOk ? (
        <View style={styles.shortcuts}>
          {todayOk ? (
            <Chip label="Today" active={selected !== null && isSameDay(selected, today)} onPress={() => setSelected(today)} />
          ) : null}
          {tomorrowOk ? (
            <Chip
              label="Tomorrow"
              active={selected !== null && isSameDay(selected, tomorrow)}
              onPress={() => setSelected(tomorrow)}
            />
          ) : null}
        </View>
      ) : null}

      <CalendarGrid daysMask={mask} today={today} selected={selected} onSelect={setSelected} />

      <Text style={styles.selectedLine}>
        {selected ? `Selected: ${formatDate(selected)}` : 'Pick a date from the calendar'}
      </Text>

      <PrimaryButton
        label="Predict delay"
        disabled={selected === null}
        loading={submitting}
        onPress={() => selected && onPredict(selected)}
      />
      {error ? <ErrorText>{error}</ErrorText> : null}
      {submitting ? <Text style={styles.hint}>The server may take up to a minute to wake up…</Text> : null}
    </View>
  );
}

function Chip({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return (
    <TouchableOpacity style={[styles.chip, active && styles.chipActive]} onPress={onPress}>
      <Text style={[styles.chipText, active && styles.chipTextActive]}>{label}</Text>
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  operates: { fontSize: 13, color: '#777', marginBottom: 12 },
  shortcuts: { flexDirection: 'row', gap: 10, marginBottom: 14 },
  chip: {
    borderWidth: 1,
    borderColor: '#1565c0',
    borderRadius: 999,
    paddingHorizontal: 18,
    paddingVertical: 8,
  },
  chipActive: { backgroundColor: '#1565c0' },
  chipText: { color: '#1565c0', fontWeight: '600' },
  chipTextActive: { color: '#fff' },
  selectedLine: { marginTop: 14, fontSize: 15, color: '#333' },
  hint: { color: '#777', marginTop: 12, fontSize: 13 },
});
