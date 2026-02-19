import os
import numpy as np
import tensorflow as tf
import tensorflow.experimental.numpy as tnp

tnp.experimental_enable_numpy_behavior()

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

DATASET_FOLDER  = '' # YOUR FOLDER
METRICS_FOLDER = DATASET_FOLDER + 'metrics/' 
MODEL_FOLDER = DATASET_FOLDER + 'models/' 
TRACES_FOLDER = DATASET_FOLDER + 'traces/'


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
).reshape(-1, 1)


def get_inv_zetas(z):
    
    potential = []
    for i in range(3329):
        potential.append(i)
    
    for i in range(3329):
        
        #assert i * 1441 * 169 % 3329 == i * 512 % 3329
        #assert i * -758 * 1441 * 169 * 169 % 3329 == i * 3063 % 3329 
        new_potential = []
        for b in potential:
       
            if i * (z * b % 3329)  % 3329 == i % 3329:
                
                new_potential.append(b)
        potential = new_potential.copy()

    return potential[0] 



# Fast Fourier Transform (FFT) layer
class FFTLayer(tf.keras.layers.Layer):
    """
    Convolution with the Fast Fourier Transform (FFT).


    This layer is used to include knowledge of the masking scheme within the network. 
    It represents the layer f_+ in Figure 8.
    """

    def __init__(self, name=''):
        super(FFTLayer, self).__init__(name=name if name != '' else 'FFTLayer_{}'.format(np.random.randint(0, 9999)))

    def convolve_fft(self, x: tf.Tensor) -> tf.Tensor:
        """
        Convolution with the Fast Fourier Transform (FFT).

        Args:
            x: Input tensor.

        Returns:
            The result of the convolution.
        """
        x_fft = tf.signal.fft(tf.cast(x, tf.complex128))
        prod_fft = self.prod_(x_fft, axis=1)
        return tf.math.real(tf.signal.ifft(prod_fft))

    def prod_(self,x, axis=1):
        """
        Applies the element-wise product along a dimension.
        """
        return tf.math.reduce_prod(x, axis=axis)

    def call(self, inputs):
        """
        Applies the convolution with the Fast Fourier Transform (FFT) to the input tensors.

        Args:
            inputs: A tuple of input tensors.

        Returns:
            The result of the convolution.
        """
        x = tf.concat([inputs[0][:, None, :], inputs[1][:, None, :]], axis=1)
        res = self.convolve_fft(x)
        return res

class ScaledDiv(tf.keras.layers.Layer):
    """
    This layer is used in the ButterflyFFT layer to scale the input tensor.
    """

    def __init__(self,mult,name = ''):
        super(ScaledDiv, self).__init__(name = name if name != '' else 'ScaledDiv{}'.format(np.random.randint(0,9999999)))
        self.mapping = np.empty((3329,),dtype = np.int64)
    
        for i in range(3329):
            self.mapping[i* mult % 3329] = i
    
    def call(self, inputs):  
        x = tnp.asarray(inputs)[:,self.mapping]
        return x

class ButterflyFFT(tf.keras.layers.Layer):
    """
    This layer is the attempt at the f^l_b layer in Figure 8.
    It is used to perform one butterfly operation using FFT.
    """
    def __init__(self,layer,side = 0,classes =3329 ,name = '',precision = tf.float32):
        super(ButterflyFFT, self).__init__(name = name)
        assert layer <= 7
        print(layer)
  
        start = 1 + sum( [2**(i) for i in range(7-layer)])
        end =   1 + sum( [2**(i) for i in range(8-layer)])

        zetas = all_zetas[start:end ]
        zetas = zetas[::-1]
    
        val = 1 if layer != 7 else 512
        zeta = zetas[side] if layer != 7 else 1397
    
        self.fft_layer = FFTLayer(name = 'fft')

        self.scale_min = ScaledDiv(-1)

        self.forward_0 = ScaledDiv(val + zeta * 169)
        self.forward_1 = ScaledDiv(val - zeta * 169)
    
        self.backward_0 = ScaledDiv(-(val - zeta * 169)%3329)
        self.backward_1 = ScaledDiv(get_inv_zetas((val + zeta * 169)%3329))
        self.backward_2 = ScaledDiv(-(val + zeta * 169)%3329)
        self.backward_3 = ScaledDiv(get_inv_zetas((val - zeta * 169)%3329)) 
        self.precision = precision


    def real_to_fft(self,x: tf.Tensor) -> tf.Tensor:
        """
        Convolution with the Fast Fourier Transform (FFT).
        """
        x_fft = tf.signal.fft(tf.cast(x, tf.complex128))
        #prod_fft = self.prod_(x_fft, axis=1)
        return x_fft
  
    def fft_to_real(self,x):
        return tf.math.real(tf.signal.ifft(x))
    
    def prod_(self,x, axis=1):
        """
        Applies the element-wise product along a dimension.
        """
        return tf.math.reduce_prod(x, axis=axis)

    def call(self, inputs):  
 
        pred0 = tnp.asarray(inputs[0],dtype = self.precision) 
        pred1 = tnp.asarray(inputs[1],dtype = self.precision)
        pred2 = tnp.asarray(inputs[2],dtype = self.precision)
        pred3 = tnp.asarray(inputs[3],dtype = self.precision)
        
        
        ###  BACKWARD BUTTERFLY#####
        
        scaled_x3 = self.scale_min(pred3)
        scaled_x1 = self.backward_0(pred1)

        fft_x1 = self.real_to_fft(scaled_x1)
        fft_x2 = self.real_to_fft(pred2)
        fft_x3 = self.real_to_fft(scaled_x3)
        fft_x2_x3 = self.prod_(tf.concat([fft_x2[:,None,:],fft_x3[:,None,:]],axis = 1))
        
        x0_concat = tf.concat([fft_x1[:,None,:],fft_x2_x3[:,None,:]],axis = 1)
        fft_x0 = self.prod_(x0_concat)
        non_scaled_x0 = self.fft_to_real(fft_x0)
        x0 = self.backward_1(non_scaled_x0)  

        scaled_x0 = self.backward_2(pred0)
        fft_x0 = self.real_to_fft(scaled_x0)
        x1_concat = tf.concat([fft_x0[:,None,:],fft_x2_x3[:,None,:]],axis = 1)
        fft_x1 = self.prod_(x1_concat)
        non_scaled_x1 = self.fft_to_real(fft_x1) 
        x1 = self.backward_3(non_scaled_x1)  

        
        ###  FORWARD BUTTERFLY #####
        
        scaled_x0 = self.forward_0(pred0)
        scaled_x1 = self.forward_1(pred1) 
        
        fft_x0 = self.real_to_fft(scaled_x0)
        fft_x1 = self.real_to_fft(scaled_x1)   
        fft_x3 = self.real_to_fft(pred3)
        

        fft_x0_x1 = self.prod_(tf.concat([fft_x0[:,None,:],fft_x1[:,None,:]],axis = 1))
        fft_x2 = self.prod_(tf.concat([fft_x0_x1[:,None,:],fft_x3[:,None,:]],axis = 1))
        x2 = self.fft_to_real(fft_x2)

        fft_x0_x1 = self.scale_min(fft_x0_x1)
        fft_x2 = self.real_to_fft(pred2)

        fft_x3 = self.prod_(tf.concat([fft_x0_x1[:,None,:],fft_x2[:,None,:]],axis = 1))
        x3 = self.fft_to_real(fft_x3)

        return x0 , x1 , x2 , x3 



class Butterfly(tf.keras.layers.Layer):
    """
    This layer represents the f^l_b layer in Figure 8.
    It performs one butterfly operation. 
    """
    def __init__(self,layer,side = 0,classes =3329 ,name = '',precision = tf.float32):
        super(Butterfly, self).__init__(name = name)
        assert layer <= 7
        dist = 128 // 2**(7-layer)

        side_str1 = '_{}_'.format(dist * side *2 ) if side != 0 else '_'
        side_str2 = '_{}_'.format(dist * side *2 + dist)   

        # The mappings are loaded to save the time it takes to compute them.
        # The mappings are computed in create_mapping.py
            
        self.map_f_left =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}.npy'.format(side_str1,layer)) 
        self.map_f_left_2 =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_left.npy'.format(side_str1,layer)) 
    
        self.map_f_right = np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}.npy'.format(side_str2,layer)) 
        self.map_f_right_2 =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_right.npy'.format(side_str1,layer)) 
    
        self.map_b_left =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_backward.npy'.format(side_str1,layer)) 
        self.map_b_left_2 =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_left_backward.npy'.format(side_str1,layer)) 
    
        self.map_b_right = np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_backward.npy'.format(side_str2,layer)) 
        self.map_b_right_2 =  np.load(DATASET_FOLDER + 'mappings/mapping_xk{}{}_right_backward.npy'.format(side_str1,layer)) 
    
    def call(self, inputs):  
 
        pred1 = tnp.asarray(inputs[0]  ,dtype = tf.float32)
        pred2 = tnp.asarray(inputs[1]  ,dtype = tf.float32)
        pred3 = tnp.asarray(inputs[2] ,dtype = tf.float32)
        pred4 = tnp.asarray(inputs[3] ,dtype = tf.float32)
    
    
        p1 = pred3   
    
        p2 = pred4[:,self.map_b_left]
        p4 =  pred2[:,self.map_b_left_2]
        p2 = p4 + p2 
        x0 = tf.reduce_logsumexp(tf.math.add(tf.expand_dims(p1,2) , p2),axis = 1)

    
   
        p2 = pred4[:,self.map_b_right]
        p3 =  pred1[:,self.map_b_right_2]
        p2 = p3 + p2 
        x1= tf.reduce_logsumexp(tf.math.add(tf.expand_dims(p1,2) , p2),axis = 1)
    
    
    
        p1 = pred1   
        
        p2 = pred2[:,self.map_f_left]
        p4 =  pred4[:,self.map_f_left_2]
        p2 = p4 + p2 
        x2 = tf.reduce_logsumexp(tf.math.add(tf.expand_dims(p1,2) , p2),axis = 1)
    
   
        p2 = pred2[:,self.map_f_right]
        p3 =  pred3[:,self.map_f_right_2]
        p2 = p3 + p2  
        x3 = tf.reduce_logsumexp(tf.math.add(tf.expand_dims(p1,2) , p2),axis = 1)
    
        return x0 , x1 , x2 , x3



class PlusLayer(tf.keras.layers.Layer):
    """
    This layer is used to include knowledge of the masking scheme within the network. 
    It represents the layer f_+ in Figure 8. It is an alternative version of FFTLayer
    that uses the mapping of the masking scheme to perform the convolution instead of using FFT.
    """
    def __init__(self,classes = 3329 ,name = '',precision = tf.float32):
        super(PlusLayer, self).__init__(name = name)
        self.mapping = np.empty((classes,classes),dtype = np.uint16)
        for i in range(classes):
            for j in range(classes):
                self.mapping[i, (i + j) % classes] = j

    def call(self, inputs):  
 
        x0 = tnp.asarray(inputs[0],dtype = tf.float32)
        x1 = tnp.asarray(inputs[1],dtype = tf.float32)

        p1 = x0
        p2 = x1[:,self.mapping]
        res = tf.einsum('ij,ijk->ik',p1,p2)
        return res

def load_model_from_name(structure , name):
    model_file  = DATASET_FOLDER +  name
    print('Loading model {}'.format(model_file))
    structure.load_weights(model_file)
    return structure   

def load_dataset_single_task(n_traces,coeff,layer,training = True,print_logs = True,folds = 16,start_idx = 0):
    assert layer >= 7, 'Layer must be between 7 and 8 for the experiment'

    print('Train for {} traces'.format(n_traces))
    if print_logs :
        str_targets = 'Loading samples and labels in order to train the single-task model for layer {}'.format(layer)
        print(str_targets)

    traces_x1 = np.load(TRACES_FOLDER + 'traces_m4_x4_1.npy')[start_idx: start_idx  + n_traces]
    traces_x2 = np.load(TRACES_FOLDER + 'traces_m4_x4_2.npy')[start_idx: start_idx  + n_traces]
    coeffs_x1 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_1.npy')[start_idx: start_idx  + n_traces,:,layer-1 if layer < 8 else layer]  
    coeffs_x2 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_2.npy')[start_idx: start_idx  + n_traces,:,layer-1 if layer < 8 else layer] 
    delta = 668

    traces = traces_x1[:,12848 : 12848 + 16*delta]
    chunk1 = np.empty((traces.shape[0],delta,16),dtype = np.int16)
    for byte in range(16):
        chunk1[:,:,byte] =  traces[:,delta*byte:delta*(byte+1)]   
    traces_x1 = chunk1
    
    traces = traces_x2
    chunk1 = np.empty((traces.shape[0],delta,16),dtype = np.int16)
    for byte in range(16):
        chunk1[:,:,byte] =  traces[:,delta*byte:delta*(byte+1)]   
    traces_x2 = chunk1
    coeffs = (coeffs_x1 + coeffs_x2) % 3329
       

    idx_i = np.array([coeff + 2 * k for k in range(folds)])
    
    traces_index = np.arange(0,n_traces)
    t_idx = traces_index[:int(n_traces * 0.90)]
    v_idx = traces_index[int(n_traces * 0.90):]
    X_profiling_dict = {}  

    t_traces_x1 = traces_x1[t_idx]
    training_traces = np.empty((int(n_traces * 0.90)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_traces_x1[:,:,fold]
    X_profiling_dict['traces_x1'] = training_traces
    
    t_traces_x2 = traces_x2[t_idx]
    training_traces = np.empty((int(n_traces * 0.90)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_traces_x2[:,:,fold]
    X_profiling_dict['traces_x2'] = training_traces

    X_validation_dict = {}  

    t_traces = traces_x1[v_idx]
    training_traces = np.empty((int(n_traces * 0.10)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_traces[:,:,fold]
    X_validation_dict['traces_x1'] = training_traces
        
    t_traces = traces_x2[v_idx]
    training_traces = np.empty((int(n_traces * 0.10)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_traces[:,:,fold]
    X_validation_dict['traces_x2'] = training_traces
        

    if print_logs :
        print('Loaded inputs')    

    Y_profiling_dict = {}

    t_coef = coeffs[t_idx]
    t_coef = t_coef[:,idx_i]
    labels_i = np.empty((int(n_traces * 0.90) * len(idx_i),),dtype = np.uint16)
    for fold in range(len(idx_i)):
        labels_i[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_coef[:,fold]
    Y_profiling_dict['output'] = labels_i
    
    Y_validation_dict = {}



    t_coef = coeffs[v_idx]
    t_coef = t_coef[:,idx_i]
    labels_i = np.empty((int(n_traces * 0.10) * len(idx_i),),dtype = np.uint16)
    for fold in range(len(idx_i)):
        labels_i[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_coef[:,fold]
    Y_validation_dict['output'] = labels_i


    if training:
        return tf.data.Dataset.from_tensor_slices((X_profiling_dict ,Y_profiling_dict)), tf.data.Dataset.from_tensor_slices(( X_validation_dict,Y_validation_dict)) 
    else:
        return (X_profiling_dict,Y_profiling_dict)    , ( X_validation_dict,Y_validation_dict)
    

def load_dataset_multi_task(n_traces,tasks,print_logs = True,training = False,start_idx = 0 , folds = 16,extra_loss = False):

    if print_logs :
        str_targets = 'Loading samples and labels in order to train the multi-task model'
        print(str_targets)
    
    traces_x1 = np.load(TRACES_FOLDER + 'traces_m4_x4_1.npy')[start_idx:start_idx + n_traces]
    traces_x2 = np.load(TRACES_FOLDER + 'traces_m4_x4_2.npy')[start_idx:start_idx + n_traces]
    coeffs_x1 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_1.npy')[start_idx:start_idx + n_traces,:,8]  
    coeffs_x2 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_2.npy')[start_idx:start_idx + n_traces,:,8] 
    coeffs_l1 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_1.npy')[start_idx:start_idx + n_traces,:,6]  
    coeffs_l2 = np.load(DATASET_FOLDER + 'intermediates_m4_x4_2.npy')[start_idx:start_idx + n_traces,:,6] 
            
    
    delta = 668


    traces = traces_x1[:,12848 : 12848 + 16*delta]
    chunk1 = np.empty((traces.shape[0],delta,16),dtype = np.int16)
    for byte in range(16):
        chunk1[:,:,byte] =  traces[:,delta*byte:delta*(byte+1)]   
    traces_x1 = chunk1
    
    traces = traces_x2
    chunk1 = np.empty((traces.shape[0],delta,16),dtype = np.int16)
    for byte in range(16):
        chunk1[:,:,byte] =  traces[:,delta*byte:delta*(byte+1)]   
    traces_x2 = chunk1

    coeffs = (coeffs_x1 + coeffs_x2) % 3329
    coeffs_l = (coeffs_l1 + coeffs_l2) % 3329



    idx_i = np.array([2 * k for k in range(folds)])

    traces_index = np.arange(0,n_traces)
    t_idx = traces_index[:int(n_traces * 0.90)]
    v_idx = traces_index[int(n_traces * 0.90):] 
    X_profiling_dict = {}  

    t_traces_x1 = traces_x1[t_idx]
    training_traces = np.empty((int(n_traces * 0.90)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_traces_x1[:,:,fold]
    X_profiling_dict['traces_x1'] = training_traces
    
    t_traces_x2 = traces_x2[t_idx]
    training_traces = np.empty((int(n_traces * 0.90)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_traces_x2[:,:,fold]
    X_profiling_dict['traces_x2'] = training_traces
            
    X_validation_dict = {}  

    t_traces = traces_x1[v_idx]
    training_traces = np.empty((int(n_traces * 0.10)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_traces[:,:,fold]
    X_validation_dict['traces_x1'] = training_traces
        
    t_traces = traces_x2[v_idx]
    training_traces = np.empty((int(n_traces * 0.10)*len(idx_i),delta),dtype = np.int16)
    for fold in range(len(idx_i)):
        training_traces[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_traces[:,:,fold]
    X_validation_dict['traces_x2'] = training_traces
    if print_logs :
        print('Loaded inputs')   

    Y_profiling_dict = {}
    for i in tasks:
        t_coef = coeffs[t_idx]
        t_coef = t_coef[:,idx_i + i]
        labels_i = np.empty((int(n_traces * 0.90) * len(idx_i),),dtype = np.uint16)
        for fold in range(len(idx_i)):
            labels_i[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_coef[:,fold]
        Y_profiling_dict['c{}'.format(i)] = labels_i
        if extra_loss :
            Y_profiling_dict['b-c{}'.format(i)] = labels_i
        
        t_coef = coeffs_l[t_idx]
        t_coef = t_coef[:,idx_i+ i]
        labels_i = np.empty((int(n_traces * 0.90) * len(idx_i),),dtype = np.uint16)
        for fold in range(len(idx_i)):
            labels_i[int(n_traces * 0.90)*fold : int(n_traces * 0.90)*(fold+1)] = t_coef[:,fold]
        Y_profiling_dict['l-c{}'.format(i)] = labels_i
        if extra_loss :
            Y_profiling_dict['b-l-c{}'.format(i)] = labels_i
                                  

    Y_validation_dict = {}

    for i in tasks:
        
        t_coef = coeffs[v_idx]
        t_coef = t_coef[:,idx_i+i]
        labels_i = np.empty((int(n_traces * 0.10) * len(idx_i),),dtype = np.uint16)
        for fold in range(len(idx_i)):
            labels_i[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_coef[:,fold]
        Y_validation_dict['c{}'.format(i)] = labels_i
        if extra_loss :
            Y_validation_dict['b-c{}'.format(i)] = labels_i
        
        t_coef = coeffs_l[v_idx]
        t_coef = t_coef[:,idx_i+i]
        labels_i = np.empty((int(n_traces * 0.10) * len(idx_i),),dtype = np.uint16)
        for fold in range(len(idx_i)):
            labels_i[int(n_traces * 0.10)*fold : int(n_traces * 0.10)*(fold+1)] = t_coef[:,fold]
        Y_validation_dict['l-c{}'.format(i)] = labels_i
        if extra_loss :
            Y_validation_dict['b-l-c{}'.format(i)] = labels_i
    if training :
            
        return tf.data.Dataset.from_tensor_slices((X_profiling_dict ,Y_profiling_dict)), tf.data.Dataset.from_tensor_slices(( X_validation_dict,Y_validation_dict)) 

    else:
            
        return( X_profiling_dict ,Y_profiling_dict) ,  (X_validation_dict,Y_validation_dict)


def get_hot_encode(label_set,classes = 256):    
    return np.eye(classes)[label_set]


    
    
    
    
    