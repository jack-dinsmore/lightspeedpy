Cube plugin
===============

The `cube` plugin provides a few scripts to help manipulate Lightspeed data cubes. These are

split
^^^^^

Splits a cube into its individual images and saves them all as fits files

stack
^^^^^

Stack individual images into one lightspeedpy data cube

shift
^^^^^

Apply shifts to each image in the data cube using a field star to correct for atmospheric distortions. If the noshift flag is set, the parameters of the PSF are written to the file instead of the image actually being shifted. By default, the shifts are performed by fitting a Moffat profile to each frame. However, a faster method is to recenter each image so the centroid is in the center of the region. This is done by passing the centroid flag.

API documentation
^^^^^^^^^^^^^^^^^

.. automodule:: lightspeedpy.cube
    :members:
    :undoc-members:
    :show-inheritance: