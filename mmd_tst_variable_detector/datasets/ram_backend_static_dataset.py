import datetime
import typing as ty
import copy

import torch
import numpy as np

from .base import (
    BaseDataset, 
    BaseStaticDataset,
    BaseRamBackendDataset,
    BaseSampleBasedDataset,
    Return_split_train_and_test 
)
from ..utils.sparse_utils import (
    ModeMatrixType,
    validate_mode_matrix,
    to_sparse_csr_tensor,
    clone_csr_tensor,
    csr_get_row_as_coo,
    csr_row_slice,
    csr_col_slice,
    csr_get_column,
    csr_cat_rows,
)


class RamBackendStaticDataset(BaseRamBackendDataset, BaseStaticDataset, BaseSampleBasedDataset):
    def __init__(self,
                 x: ty.Any,
                 y: ty.Any,
                 variable_label: ty.Optional[str] = None,
                 mode_matrix: ModeMatrixType = "dense"):
        """A dataset container holding a pair of Z=(X, Y). This class corresponds to a variable Z_{XY}.
        The two variables X, Y should be supposed to pairs. Call `shuffle_data` method to generate a variable Z_{X \times Y}.

        :param x:
        :param y:
        :param variable_label:
        :param mode_matrix: Matrix storage/compute mode, either 'dense' or 'csr'.
        """
        self.mode_matrix: ModeMatrixType = validate_mode_matrix(mode_matrix)
        self.variable_label = variable_label

        if self.mode_matrix == "csr":
            x = to_sparse_csr_tensor(x)
            y = to_sparse_csr_tensor(y)
            self.data_format_x = 'vector'
            self.data_format_y = 'vector'
            self.n_sample_x = x.shape[0]
            self.n_sample_y = y.shape[0]
            self._dimension_x = (x.shape[1],)
            self._dimension_y = (y.shape[1],)
            self._x = x
            self._y = y
        else:
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x)
            if isinstance(y, np.ndarray):
                y = torch.from_numpy(y)
            # end if

            self.data_format_x = self.__check_data_form(x)
            self.data_format_y = self.__check_data_form(y)

            self.n_sample_x = len(x)
            self.n_sample_y = len(y)

            self._dimension_x = self.__get_dimensions(x, self.data_format_x)
            self._dimension_y = self.__get_dimensions(y, self.data_format_y)

            self._x = x
            self._y = y
        # end if

    def close(self):
        pass

    def __getitem__(self, idx: int) -> ty.Tuple[torch.Tensor, torch.Tensor]:
        idx_x = idx % self.n_sample_x
        idx_y = idx % self.n_sample_y

        if self.mode_matrix == "csr":
            return csr_get_row_as_coo(self._x, idx_x), csr_get_row_as_coo(self._y, idx_y)
        # end if

        if self.data_format_x == 'vector':
            __x = self._x[idx_x]
        elif self.data_format_x == 'matrix':
            __x = self.flatten_matrix_to_vector(self._x[idx])
        else:
            raise NotImplementedError()

        if self.data_format_y == 'vector':
            __y = self._y[idx_y]
        elif self.data_format_y == 'matrix':
            __y = self.flatten_matrix_to_vector(self._y[idx])
        else:
            raise NotImplementedError()

        return __x, __y

    def __len__(self) -> int:
        # The length of the dataset is the maximum of the two sample sizes.
        return max(self.n_sample_x, self.n_sample_y)

    def get_all_samples(self) -> ty.Tuple[torch.Tensor, torch.Tensor]:
        if self.mode_matrix == "csr":
            if self.n_sample_x == self.n_sample_y:
                return self._x, self._y
            # end if
            n_total = len(self)
            idx_x = [__i % self.n_sample_x for __i in range(n_total)]
            idx_y = [__i % self.n_sample_y for __i in range(n_total)]
            return csr_row_slice(self._x, idx_x), csr_row_slice(self._y, idx_y)
        # end if
        __seq_t_xy = [self.__getitem__(__i) for __i in range(len(self))]
        __seq_x = torch.stack([t[0] for t in __seq_t_xy])
        __seq_y = torch.stack([t[1] for t in __seq_t_xy])

        return __seq_x, __seq_y

    def get_samples_at_dimension_d(self, index_d: int) -> ty.Tuple[torch.Tensor, torch.Tensor]:
        if self.mode_matrix == "csr":
            __x = csr_get_column(self._x, index_d)
            __y = csr_get_column(self._y, index_d)
            assert __x.shape[0] == __y.shape[0], f'Not equal sample numbers. N(X)={__x.shape[0]} N(Y)={__y.shape[0]}'
            return __x, __y
        # end if
        if self.data_format_x == 'vector':
            __x = self._x[:, index_d]
            __y = self._y[:, index_d]
        elif self.data_format_x == 'matrix':
            __x_orig = torch.flatten(self._x, start_dim=1)
            __y_orig = torch.flatten(self._y, start_dim=1)
            __x = __x_orig[:, index_d]
            __y = __y_orig[:, index_d]
        else:
            raise NotImplementedError()
        # end if
        
        assert __x.shape[0] == __y.shape[0], f'Not equal sample numbers. N(X)={__x.shape[0]} N(Y)={__y.shape[0]}'
        return __x, __y

    @staticmethod
    def __check_data_form(x: torch.Tensor) -> str:
        """
        Args:
            x:
            y:
        Returns: either of {vector, matrix}
        """
        if len(x.shape) == 2:
            return 'vector'
        elif len(x.shape) == 3:
            return 'matrix'
        else:
            raise Exception(f'Undefined case. X is {x.shape}')

    @staticmethod
    def __get_dimensions(data: torch.Tensor, data_format: str) -> ty.Tuple[int, ...]:
        if data_format == 'vector':
            return (data.shape[1],)
        elif data_format == 'matrix':
            return data.shape[1:]
        else:
            raise NotImplementedError()
        
    def __deepcopy__(self, memo: ty.Dict[int, ty.Any]) -> "RamBackendStaticDataset":
        if self.mode_matrix == "csr":
            return RamBackendStaticDataset(
                x=clone_csr_tensor(self._x),
                y=clone_csr_tensor(self._y),
                variable_label=copy.deepcopy(self.variable_label, memo),
                mode_matrix="csr",
            )
        # end if
        return RamBackendStaticDataset(
            x=copy.deepcopy(self._x, memo),
            y=copy.deepcopy(self._y, memo),
            variable_label=copy.deepcopy(self.variable_label, memo),
            mode_matrix=self.mode_matrix,
        )
    # end def

    def copy_dataset(self) -> "SimpleDataset":
        return copy.deepcopy(self)

    @staticmethod
    def flatten_matrix_to_vector(data: torch.Tensor) -> torch.Tensor:
        """Flattening a matrix into vector if the incoming data is a matrix form."""
        return torch.flatten(data, start_dim=0)
    
    def get_dimension_data_space(self) -> ty.Tuple[int,...]:
        _dim_x = self.get_dimension_flattened()
        return tuple([_dim_x])

    def get_dimension_flattened(self) -> int:
        if self.data_format_x == 'vector':
            __x = self._dimension_x[0]
        elif self.data_format_x == 'matrix':
            __x = np.prod(self._dimension_x).item()
        else:
            raise NotImplementedError()

        if self.data_format_y == 'vector':
            __y = self._dimension_y[0]
        elif self.data_format_y == 'matrix':
            __y = np.prod(self._dimension_y).item()
        else:
            raise NotImplementedError()

        assert __x == __y, f'Inconsistent dimension. X={__x} Y={__y}'
        
        return __x
    
    def merge_new_dataset(self, dataset_obj: "BaseDataset") -> "BaseDataset":
        assert type(self) == type(dataset_obj), f'Inconsistent dataset type. {type(self)} vs {type(dataset_obj)}'
        
        if self.mode_matrix == "csr":
            sample_whole_x = csr_cat_rows([self._x, dataset_obj._x])
            sample_whole_y = csr_cat_rows([self._y, dataset_obj._y])
            return SimpleDataset(sample_whole_x, sample_whole_y, mode_matrix="csr")
        # end if

        sample_whole_x = torch.cat([self._x, dataset_obj._x], dim=0)
        sample_whole_y = torch.cat([self._y, dataset_obj._y], dim=0)
        
        new_sample_size = len(self) + len(dataset_obj)
        
        return SimpleDataset(sample_whole_x, sample_whole_y, mode_matrix=self.mode_matrix)

    
    def get_random_data_id(self, n_samples: int, random_seed: ty.Optional[int] = None) -> ty.List[int]:
        generator = self.get_torch_random_generator(random_seed)
        perm = torch.randperm(self.n_sample_x, generator=generator)
        idx = perm[:n_samples]
        return idx.tolist()

    def get_subsample_dataset(self, 
                              n_samples: ty.Optional[int] = None, 
                              sample_ids: ty.Optional[ty.List[int]] = None,
                              random_seed: ty.Optional[int] = None
                              ) -> ty.Tuple[ty.List[int], "SimpleDataset"]:
        assert n_samples is not None or sample_ids is not None, 'Either of n_samples or sample_ids should be specified.'
        if sample_ids is None:
            sub_data_index = self.get_random_data_id(n_samples, random_seed)
        else:
            sub_data_index = sample_ids
        # end if

        if self.mode_matrix == "csr":
            sub_datset = SimpleDataset(
                csr_row_slice(self._x, sub_data_index),
                csr_row_slice(self._y, sub_data_index),
                mode_matrix="csr",
            )
            return sub_data_index, sub_datset
        # end if
            
        sub_datset = SimpleDataset(copy.deepcopy(self._x[sub_data_index, :]), copy.deepcopy(self._y[sub_data_index, :]), mode_matrix=self.mode_matrix)
        return sub_data_index, sub_datset

    def get_bootstrap_dataset(self, seed: ty.Optional[int] = None) -> ty.Tuple[ty.Tuple[ty.List[int], ty.List[int]], "SimpleDataset"]:
        if seed is None:
            seed = datetime.datetime.now().second
        # end if
        rng = np.random.RandomState(seed)
        boot_sample_x_id = rng.choice(range(0, self.n_sample_x), size=self.n_sample_x, replace=True)
        boot_sample_y_id = rng.choice(range(0, self.n_sample_y), size=self.n_sample_x, replace=True)
        sub_data_index = (boot_sample_x_id, boot_sample_y_id)

        if self.mode_matrix == "csr":
            sub_datset = SimpleDataset(
                csr_row_slice(self._x, boot_sample_x_id.tolist()),
                csr_row_slice(self._y, boot_sample_y_id.tolist()),
                mode_matrix="csr",
            )
            return sub_data_index, sub_datset
        # end if

        sub_datset = SimpleDataset(copy.deepcopy(self._x[boot_sample_x_id, :]), copy.deepcopy(self._y[boot_sample_y_id, :]), mode_matrix=self.mode_matrix)
        return sub_data_index, sub_datset

    def get_selected_variables_dataset(self, selected_variables: ty.List[int]) -> "SimpleDataset":
        if self.mode_matrix == "csr":
            selected_list = list(selected_variables)
            return SimpleDataset(
                csr_col_slice(self._x, selected_list),
                csr_col_slice(self._y, selected_list),
                mode_matrix="csr",
            )
        # end if
        seq_tuple_tensor_xy = [self.__getitem__(__i) for __i in range(self.__len__())]
        dim_x = self.get_dimension_flattened()

        x = torch.zeros(len(seq_tuple_tensor_xy), dim_x)
        y = torch.zeros(len(seq_tuple_tensor_xy), dim_x)

        for __i_sample, __t_xy in enumerate(seq_tuple_tensor_xy):
            __x_vector: torch.Tensor = __t_xy[0]
            __y_vector: torch.Tensor = __t_xy[1]

            x[__i_sample] = __x_vector
            y[__i_sample] = __y_vector
        # end for

        return SimpleDataset(x[:, selected_variables], y[:, selected_variables], mode_matrix=self.mode_matrix)

    def split_train_and_test(self, 
                             train_ratio: float = 0.8, 
                             random_seed: int = 42) -> Return_split_train_and_test:
        n_sample_train = int(self.__len__() * train_ratio)
        seq_sample_id = range(0, self.__len__())
        
        seq_train_id, train_dataset = self.get_subsample_dataset(
            n_samples=n_sample_train,
            random_seed=random_seed)
        
        set_test_sample_id = set(seq_sample_id) - set(seq_train_id)
        seq_test_id, test_dataset = self.get_subsample_dataset(
            sample_ids=list(set_test_sample_id))        
        
        return Return_split_train_and_test(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            train_test_sample_ids=(seq_train_id, seq_test_id)
        )


# ==========================================

SimpleDataset = RamBackendStaticDataset
