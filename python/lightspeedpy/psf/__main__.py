import argparse
from .psf import fit_moffat
from ..cli import initialize_logger
initialize_logger()

def main():
    parser = argparse.ArgumentParser(prog="lightspeedpy.psf", description="Fit a Moffat PSF to an image of proto-Lightspeed data")
    parser.add_argument("--input", required=True, help="Input image")
    parser.add_argument("--roi", required=True, help="Region in which to fit a PSF. The center will be taken as the initial position and the radius as the ROI")
    fit_moffat(parser.parse_args())

if __name__ == "__main__":
    main()