# Approach and limitations

The solver compares small grayscale representations of each frame, then uses
ORB feature matches to refine the strongest visual-neighbor candidates. It
assembles those matches into a single path, falling back to visual similarity to
join any disconnected paths.

The direction of a path is inherently ambiguous when filenames, timestamps, and
audio carry no ordering information. This implementation returns a deterministic
orientation, so the reverse sequence may be equally plausible. Similar-looking
scenes and abrupt cuts can also make individual links unreliable. It does not
perform OCR: on the supplied digits example, it places 5 before 4.
