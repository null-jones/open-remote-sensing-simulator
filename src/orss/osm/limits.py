"""Limits the OpenStreetMap readers apply to every file, with their reasons.

An extract is untrusted input. A file beyond any limit raises
:class:`orss.errors.OsmLimitError`; the readers check as they go, so memory stays bounded.
ORSS scenes cover a few kilometres, so the limits leave ample room for real extracts of that
size. Cut a larger file into smaller areas.
"""

MAX_FILE_BYTES = 256 * 2**20
"""Largest file. A dense city square kilometre is some tens of MiB of OSM XML."""

MAX_ELEMENTS = 1_000_000
"""Most nodes, ways and relations together. This, :data:`MAX_REFERENCES`,
:data:`MAX_TOTAL_TAGS` and :data:`MAX_TOTAL_TEXT_CHARS` together keep what reading any file
takes to about 1.2 GiB. A town of 14 000 buildings has 300 000."""

MAX_REFERENCES = 2_000_000
"""Most way node references, relation members and geometry points together: each costs
memory without being an element."""

MAX_TOTAL_TAGS = 1_500_000
"""Most tags in the file."""

MAX_TAGS_PER_ELEMENT = 1_000
"""Most tags on one element. Heavily translated real objects have a few hundred."""

MAX_BOUNDS = 1_000
"""Most declared bounding boxes: a merged file has one for each input."""

MAX_JSON_KEYS = 64
"""Most top-level keys of an Overpass JSON reply (a real one has four or five)."""

MAX_TEXT_CHARS = 1_024
"""Longest tag key, tag value, member role, generator or notice. The OSM API stops at 255;
the margin admits files from other editors."""

MAX_WAY_NODES = 10_000
"""Most node references of one way. The OSM API stops at 2 000."""

MAX_RELATION_MEMBERS = 50_000
"""Most members of one relation. The OSM API stops at 32 000."""

MAX_XML_TOKEN_BYTES = 64 * 1024
"""Longest run of an OSM XML file without ``<``. It bounds the size of any one start tag,
which the XML parser holds whole before the reader sees it."""

MAX_XML_ATTRIBUTES = 32
"""Most attributes on one XML element (OSM uses at most about ten)."""

MAX_XML_ATTRIBUTE_NAMES = 256
"""Most different attribute names in a file: the XML parser keeps each name for good."""

MAX_JSON_ELEMENT_BYTES = 16 * 2**20
"""Largest single entry of ``elements`` in Overpass JSON, which is parsed whole. A relation
at the member limit is about 2 MiB without geometry."""

MAX_JSON_HEADER_BYTES = 64 * 1024
"""Largest top-level JSON value other than ``elements``."""

MAX_JSON_ELEMENT_DEPTH = 6
"""Deepest nesting inside one element, the element itself being level 1. The deepest real
case is element, ``members``, member, ``geometry``, point (5)."""

MAX_NUMBER_CHARS = 40
"""Longest number: a coordinate has about 12 characters and an id at most 20."""

MAX_PBF_HEADER_BYTES = 64 * 1024
"""Largest PBF ``BlobHeader``; the format's own limit."""

MAX_PBF_BLOB_BYTES = 32 * 2**20
"""Largest PBF blob, stored or inflated; the format's own limit."""

MAX_PBF_DATA_BYTES = 512 * 2**20
"""Most inflated bytes of a whole PBF file, which bounds the work a small file can ask for.
A file of real data inflates about 1.4 times, so one at :data:`MAX_FILE_BYTES` fits."""

MAX_PBF_FIELDS = 40_000_000
"""Most decoding work of one PBF file: a protobuf field counts 1 (2 with a number over five
bytes), an entry of a primitive group (an element, or a whole group of dense nodes) 4 more, and
a block 32. Packed numbers are not counted; the element and reference limits bound them. A file
of real data at :data:`MAX_ELEMENTS` needs about 5 million, and about 32 million if every
element were written plainly; the costliest crafted files reach the limit in under a minute."""

MAX_TOTAL_TEXT_CHARS = 8 * 2**20
"""Most characters of the distinct strings of one file together (at most 32 MiB as Python
holds them). Repeats are held once and count once."""

MAX_PBF_UNUSED_FIELDS = 1_000_000
"""Most fields of a PBF file that carry nothing: unknown ones, a single value given again, and
the marks and contents of protobuf groups. Real writers make none or a few for each block; a
file of a few kilobytes can otherwise ask for millions. Reading a million takes about 2 s."""

MAX_PBF_GROUPS = 100_000
"""Most primitive groups of one PBF file. Writers put one in a block of 8 000 elements."""

MAX_PBF_STRINGS = 1_000_000
"""Most entries of one block's string table. Writers put 8 000 elements in a block."""

MAX_RING_EDGES = 100_000
"""Most edges of one area (a way, or all the ways of a multipolygon)."""

MAX_RING_POINTS = 20_000
"""Most corners of one ring of an area."""

MAX_RINGS_PER_AREA = 5_000
"""Most rings of one area (the outlines and holes of a multipolygon)."""

CORNER_WORK = 10
"""What one corner compared for nesting counts towards :data:`MAX_SEGMENT_TESTS`: it takes
about ten times as long as a test of two segments."""

MAX_BOX_AREA_EDGES = 125_000
"""Most edges of all the areas of one box of a place (:mod:`orss.services.place_job`), some
thirty times what a 600 m box of a town has; joining them takes about 10 s at most."""

MAX_SEGMENT_TESTS = 100_000_000
"""Work allowed for the areas of one extract, in units of one test of two segments: crossing
tests, and ring corners and boxes compared for nesting. Real outlines need far less, and crafted
ones could otherwise take hours."""

MAX_AREA_EDGES = 1_000_000
"""Most edges of all the areas of one extract together (a way listed by many relations counts
each time). Joining them takes about a minute at most."""

MAX_FEATURE_POSITIONS = 1_000_000
"""Most positions of all features together, about 0.5 GB of memory. A relation can list one long
way many times, so this is not bounded by the size of the file."""
