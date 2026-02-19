import numpy as np
import os 


if not os.path.exists('mappings'):
    os.makedirs('mappings')


from tqdm import tqdm

all_zetas = np.array(
    [
        -1044, -758, -359, -1517, 1493, 1422, 287, 202, -171, 622, 1577, 182,
        962, -1202, -1474, 1468, 573, -1325, 264, 383, -829, 1458, -1602, -130,
        -681, 1017, 732, 608, -1542, 411, -205, -1571, 1223, 652, -552, 1015,
        -1293, 1491, -282, -1544, 516, -8, -320, -666, -1618, -1162, 126, 1469,
        -853, -90, -271, 830, 107, -1421, -247, -951, -398, 961, -1508, -725,
        448, -1065, 677, -1275, -1103, 430, 555, 843, -1251, 871, 1550, 105,
        422, 587, 177, -235, -291, -460, 1574, 1653, -246, 778, 1159, -147,
        -777, 1483, -602, 1119, -1590, 644, -872, 349, 418, 329, -156, -75,
        817, 1097, 603, 610, 1322, -1285, -1465, 384, -1215, -136, 1218, -1335,
        -874, 220, -1187, -1659, -1185, -1530, -1278, 794, -1510, -854, -870,
        478, -108, -308, 996, 991, 958, -1460, 1522, 1628,
    ],
    dtype=np.int16,
)

def get_inv_zetas(z):
    inv_zetas = []
    for elem in z:
        c2 = elem 
        potential = []
        for i in range(3329):
            potential.append(i)
        
        for i in range(3329):
            
            #assert i * 1441 * 169 % 3329 == i * 512 % 3329
            #assert i * -758 * 1441 * 169 * 169 % 3329 == i * 3063 % 3329 
            new_potential = []
            for b in potential:
                c =  i * c2 * 169 % 3329 
                if c * 2 * b % 3329 == i % 3329:
                    
                    new_potential.append(b)
            potential = new_potential.copy()
        inv_zetas.append(potential[0])
    return inv_zetas 

layer = 7
dist = 2**layer
start = 1 + sum( [2**(i) for i in range(7-layer)])
end =   1 + sum( [2**(i) for i in range(8-layer)])
sides = 2**(7-layer)
zetas = all_zetas[start:end ]
zetas = zetas[::-1]
inv_zetas = get_inv_zetas(zetas)
                
for side in tqdm(range(sides)):
    side_str = '' if side == 0 else '_{}'.format(2*dist * side)
    side_str2 =  '_{}'.format(2*dist * side + dist)
    
    mapping1 = np.zeros((3329,3329),dtype = np.uint16)
    mapping2 = np.zeros((3329,3329),dtype = np.uint16)

    for x1 in range(3329):
        for x2 in range(3329):
            mapping1[x1,np.int64(x1 + x2)  % 3329] = x2
            mapping2[x1,np.int64(x2 - x1) * zetas[side] * 169 % 3329] =  x2
    

    np.save('mappings/mapping_xk{}_{}'.format(side_str,layer),mapping1)
    np.save('mappings/mapping_xk{}_{}'.format(side_str2,layer),mapping2)

    mapping1 = np.zeros((3329,3329),dtype = np.uint16)
    mapping2 = np.zeros((3329,3329),dtype = np.uint16)
    
    for x3 in range(3329):
        for x4 in range(3329):
            
            mapping1[x3,(np.int64(x3) * 1665 - np.int64(x4) * inv_zetas[side]) % 3329] = x4
            mapping2[x3,(np.int64(x3) * 1665 + np.int64(x4) * inv_zetas[side])  % 3329] = x4    

    np.save('mappings/mapping_xk{}_{}_backward'.format(side_str,layer),mapping1)
    np.save('mappings/mapping_xk{}_{}_backward'.format(side_str2,layer),mapping2)
    
    
    mapping1 = np.zeros((3329,3329),dtype = np.uint16)
    mapping2 = np.zeros((3329,3329),dtype = np.uint16)
    
    for x1 in range(3329):
        for x2 in range(3329):            
            mapping1[x1,np.int64(x1 + x2)  % 3329] =  np.int64(x2 - x1) * zetas[side] * 169% 3329
            mapping2[x1,np.int64(x2 - x1) * zetas[side] * 169% 3329] =  np.int64(x1 + x2)  % 3329
    np.save('mappings/mapping_xk{}_{}_left'.format(side_str,layer),mapping1)
    np.save('mappings/mapping_xk{}_{}_right'.format(side_str,layer),mapping2)
    
    mapping1 = np.zeros((3329,3329),dtype = np.uint16)
    mapping2 = np.zeros((3329,3329),dtype = np.uint16)
    for x3 in range(3329):
        for x4 in range(3329):
            
            mapping1[x3,(np.int64(x3) * 1665 - np.int64(x4) * inv_zetas[side]) % 3329] =  (np.int64(x3) * 1665 + np.int64(x4) * inv_zetas[side])  % 3329
            mapping2[x3,(np.int64(x3) * 1665 + np.int64(x4) * inv_zetas[side])  % 3329] =  (np.int64(x3) * 1665 - np.int64(x4) * inv_zetas[side]) % 3329

    np.save('mappings/mapping_xk{}_{}_left_backward'.format(side_str,layer),mapping1)
    np.save('mappings/mapping_xk{}_{}_right_backward'.format(side_str,layer),mapping2)




