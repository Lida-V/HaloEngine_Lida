"""空気による減衰（ISO 9613-1 の式）と音速。"""
import numpy as np


def speed(celsius=20.):
    return 331.3*np.sqrt(1+celsius/273.15)


def absorption(f, celsius=20., humidity=50.):
    """1気圧での純音の減衰 dB/m。"""
    f = np.asarray(f, float)
    T = celsius+273.15
    t = T/293.15
    h = humidity*10**(-6.8346*(273.16/T)**1.261+4.6151)
    fo = 24+4.04e4*h*(.02+h)/(.391+h)
    fn = t**-.5*(9+280*h*np.exp(-4.170*(t**(-1/3)-1)))
    return 8.686*f*f*(1.84e-11*t**.5+t**-2.5*(.01275*np.exp(-2239.1/T)/(fo+f*f/fo)
                                              + .1068*np.exp(-3352./T)/(fn+f*f/fn)))
