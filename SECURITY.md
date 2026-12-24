# Security

The most severe fault of this program is an identifier that remains in a de-identified file. The second is access to the
images by another person while the app runs. Please report both in private:

**[Report a vulnerability](https://github.com/shuheimisawa/ultrasound-deidentification/security/advisories/new)** (on GitHub:
*Security* > *Report a vulnerability*).

**Never attach a patient file, not even a de-identified one**, or a screenshot of one. Useful information:

- the type of file, for example *DICOM cine loop, color, scanner model X*
- the location of the identifier: header field or position in the image
- if possible, a file with the same fault that was not made from a patient's data.

If files containing identifiers have already been shared, inform the data protection officer first.

The method of de-identification, its known limitations and its verification are described in
[docs/safety.md](docs/safety.md).
