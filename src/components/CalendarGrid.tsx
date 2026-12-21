import { useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { addDays, isSameDay, isSelectableDate, MAX_DAYS_AHEAD } from '../lib/schedule';

interface Props {
  /** Weekdays the chosen flight operates on (bit0=Mon..bit6=Sun). */
  daysMask: number;
  today: Date;
  selected: Date | null;
  onSelect: (date: Date) => void;
}

// A custom grid rather than the native date picker: neither iOS nor Android's
// native picker can disable arbitrary non-contiguous dates (e.g. "Mon/Wed/Fri
// only"), only a contiguous min..max range.
const WEEKDAY_HEADERS = ['S', 'M', 'T', 'W', 'T', 'F', 'S']; // Sunday-first, like US calendars

function monthStart(date: Date): Date {
  return new Date(date.getFullYear(), date.getMonth(), 1);
}

export default function CalendarGrid({ daysMask, today, selected, onSelect }: Props) {
  const [visibleMonth, setVisibleMonth] = useState(() => monthStart(selected ?? today));

  const firstMonth = monthStart(today);
  const lastMonth = monthStart(addDays(today, MAX_DAYS_AHEAD));
  const canGoPrev = visibleMonth.getTime() > firstMonth.getTime();
  const canGoNext = visibleMonth.getTime() < lastMonth.getTime();

  const year = visibleMonth.getFullYear();
  const month = visibleMonth.getMonth();
  const leadingBlanks = new Date(year, month, 1).getDay(); // 0 = Sunday
  const daysInMonth = new Date(year, month + 1, 0).getDate();

  const cells: (Date | null)[] = [
    ...Array<null>(leadingBlanks).fill(null),
    ...Array.from({ length: daysInMonth }, (_, i) => new Date(year, month, i + 1)),
  ];
  while (cells.length % 7 !== 0) cells.push(null);
  const rows: (Date | null)[][] = [];
  for (let i = 0; i < cells.length; i += 7) rows.push(cells.slice(i, i + 7));

  const shiftMonth = (delta: number) =>
    setVisibleMonth(new Date(visibleMonth.getFullYear(), visibleMonth.getMonth() + delta, 1));

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <TouchableOpacity
          onPress={() => shiftMonth(-1)}
          disabled={!canGoPrev}
          style={styles.navButton}
          accessibilityLabel="Previous month"
        >
          <Text style={[styles.navText, !canGoPrev && styles.navTextDisabled]}>‹</Text>
        </TouchableOpacity>
        <Text style={styles.monthTitle}>
          {visibleMonth.toLocaleDateString(undefined, { month: 'long', year: 'numeric' })}
        </Text>
        <TouchableOpacity
          onPress={() => shiftMonth(1)}
          disabled={!canGoNext}
          style={styles.navButton}
          accessibilityLabel="Next month"
        >
          <Text style={[styles.navText, !canGoNext && styles.navTextDisabled]}>›</Text>
        </TouchableOpacity>
      </View>

      <View style={styles.row}>
        {WEEKDAY_HEADERS.map((d, i) => (
          <Text key={i} style={styles.weekdayHeader}>
            {d}
          </Text>
        ))}
      </View>

      {rows.map((row, r) => (
        <View key={r} style={styles.row}>
          {row.map((date, c) => {
            if (!date) return <View key={c} style={styles.cell} />;
            const selectable = isSelectableDate(daysMask, date, today);
            const isSelected = selected !== null && isSameDay(date, selected);
            const isToday = isSameDay(date, today);
            return (
              <TouchableOpacity
                key={c}
                style={styles.cell}
                disabled={!selectable}
                onPress={() => onSelect(date)}
                accessibilityLabel={date.toDateString()}
                accessibilityState={{ disabled: !selectable, selected: isSelected }}
              >
                <View
                  style={[
                    styles.dayCircle,
                    isToday && styles.todayRing,
                    isSelected && styles.selectedCircle,
                  ]}
                >
                  <Text
                    style={[
                      styles.dayText,
                      !selectable && styles.dayTextDisabled,
                      isSelected && styles.dayTextSelected,
                    ]}
                  >
                    {date.getDate()}
                  </Text>
                </View>
              </TouchableOpacity>
            );
          })}
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { borderWidth: 1, borderColor: '#ddd', borderRadius: 12, padding: 10 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  navButton: { paddingHorizontal: 14, paddingVertical: 4 },
  navText: { fontSize: 26, color: '#1565c0' },
  navTextDisabled: { color: '#ccc' },
  monthTitle: { fontSize: 16, fontWeight: '700' },
  row: { flexDirection: 'row' },
  weekdayHeader: {
    flex: 1,
    textAlign: 'center',
    fontSize: 12,
    fontWeight: '600',
    color: '#888',
    paddingVertical: 6,
  },
  cell: { flex: 1, aspectRatio: 1, alignItems: 'center', justifyContent: 'center' },
  dayCircle: {
    width: '84%',
    aspectRatio: 1,
    borderRadius: 999,
    alignItems: 'center',
    justifyContent: 'center',
  },
  todayRing: { borderWidth: 1.5, borderColor: '#1565c0' },
  selectedCircle: { backgroundColor: '#1565c0' },
  dayText: { fontSize: 15, color: '#111' },
  dayTextDisabled: { color: '#c8c8c8' },
  dayTextSelected: { color: '#fff', fontWeight: '700' },
});
