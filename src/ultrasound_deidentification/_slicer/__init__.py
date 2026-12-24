"""Code adapted from SlicerUltrasound, https://github.com/SlicerUltrasound/SlicerUltrasound (MIT, see LICENSE here).

Origin: the SlicerUltrasound contributors wrote Anonymize Ultrasound; the author of this project wrote the faster
version (Anonymize Ultrasound Fast) and its batch tool, from which these parts were taken:

    dicom_header.py   common_fast/dicom_file_manager.py and uid_remap.py
    image_area.py     common_fast/masking.py, us_anon_batch/fallback.py and quality.py

They are stricter than the originals: no identifier of the source file is ever copied to the output, and no text or date
unless the person chooses to keep the name of the scanner or the dates, which are then moved.
annotation_file.py is new. It reads and writes the JSON files of SlicerUltrasound.
"""
