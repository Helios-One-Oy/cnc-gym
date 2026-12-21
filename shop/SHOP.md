# The CNC Gym shop

One machine, one tool crib. Plan for these only.

## Machine
A Haas VF-2 vertical mill, 3 axes (shop/machine.json):
- Travels X 30 in, Y 16 in, Z 20 in. Table 36 x 14 in.
- Spindle CT40, 8,100 rpm, 30 hp. Rigid tapping.
- 20-pocket carousel changer: tools T1 to T20. Tool diameter at most 3.5 in (a face mill over its inserts),
  length at most 11 in from the gauge line, weight at most 12 lb.
- Cutting feed up to 650 in/min, rapids 1,000 in/min.
- Flood coolant (M08). No through-spindle coolant.
- Control: Haas NGC, Fanuc-style G-code. Work offsets G54 to G59 and G154 P1 to P99.

## Tools
shop/crib.json lists every tool and holder. A program may use only these. Each row gives type, diameter,
flute length, overall length, shank, corner radius, point angle, flutes, material and a default holder.
In tools.json you pick a crib id, a pocket number and the stick-out.

## Workholding
- One 6 in machinist vise, 6 in jaw width, opens to 9 in.
- Hard jaws (smooth, steel) and aluminium soft jaws that you may cut to the part.
- Parallels from 1/2 in to 2-1/4 in high, in 1/4 in steps.
- A work stop on the vise.
- A 12 x 18 in aluminium fixture plate with a 1 in grid of 1/2-13 tapped holes and two 1/2 in dowel holes.
- Angle blocks: 15, 30, 45 and 60 degrees. A 1-2-3 block pair. V-blocks.
- Toe clamps and step clamps for the table.

## Zero and probing
- Work offsets are picked up with the spindle probe or an edge finder.
- Tool lengths are measured; the gate assumes G43 H with the tool's own number.

## What can be measured
Calipers and micrometers to 0.0001 in, a height gauge on a granite plate, bore gauges and pin gauges,
thread plug gauges for the crib's taps, a dial indicator on the spindle. There is no CMM.

## Material
Bar, plate and saw-cut blanks in aluminium, steel, stainless and plastics. The task says the material.
